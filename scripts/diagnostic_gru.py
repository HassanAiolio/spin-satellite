import argparse
import csv
import os

import numpy as np
import torch
import yaml

from scripts.regression import monomes
from src.evaluate import erreur_relative
from src.models.gru import Observateur
from src.train import temps_valide
from src.train_obs import couper


def tenseur(a):
    return torch.tensor(a, dtype=torch.float32)


def r2_inerties(fiche_train, I_train, fiche, I):
    # si la fiche décrit le satellite, un polynôme de degré 3 doit y retrouver I1 et I2
    coefs = np.linalg.lstsq(monomes(fiche_train, 3), I_train[:, :2], rcond=None)[0]
    pred = monomes(fiche, 3) @ coefs
    vrai = I[:, :2]
    return 1 - ((pred - vrai) ** 2).sum(axis=0) / ((vrai - vrai.mean(axis=0)) ** 2).sum(axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dossiers", nargs="+")
    dossiers = p.parse_args().dossiers
    lignes = []
    for dossier in dossiers:
        with open(f"{dossier}/config.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        d = np.load(cfg["donnees"])
        omega, I, dt = d["omega"], d["inerties"], float(d["dt"])
        modele = Observateur(cfg["largeur"])
        modele.load_state_dict(torch.load(f"{dossier}/best.pt"))
        fiches = {}
        for ensemble in ["train", "val"]:
            mesures, vrai = couper(omega[d[ensemble]], cfg["n_obs"], cfg["sigma"])
            v = tenseur(vrai)
            n_pas = vrai.shape[1] - 1
            with torch.no_grad():
                x0, fiche = modele.lire(tenseur(mesures))
                pred = modele.mlp.rollout(x0, fiche, n_pas, dt)
                # la même fiche, mais avec le vrai départ : ce qui reste vient de la fiche et du MLP
                pred_vrai_depart = modele.mlp.rollout(v[:, 0], fiche, n_pas, dt)
            fiches[ensemble] = fiche.double().numpy()
            r2 = r2_inerties(fiches["train"], I[d["train"]], fiches[ensemble], I[d[ensemble]])
            lignes.append({
                "run": os.path.basename(os.path.normpath(dossier)), "sigma": cfg["sigma"],
                "ensemble": ensemble,
                "temps_valide": round(temps_valide(pred, v, dt).mean().item(), 1),
                "avec_vrai_depart": round(temps_valide(pred_vrai_depart, v, dt).mean().item(), 1),
                "erreur_depart": round(np.median(erreur_relative(x0.double().numpy(), vrai[:, 0])), 4),
                "erreur_mesure": round(np.median(erreur_relative(mesures[:, -1], vrai[:, 0])), 4),
                "r2_I1": round(r2[0], 3), "r2_I2": round(r2[1], 3)})

    nom = "resultats/diagnostic_gru.csv"
    with open(nom, "w", newline="") as f:
        table = csv.DictWriter(f, lignes[0].keys())
        table.writeheader()
        table.writerows(lignes)
    print(open(nom).read())


if __name__ == "__main__":
    main()
