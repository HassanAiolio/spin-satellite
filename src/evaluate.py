import argparse
import csv
import json
import os
from multiprocessing import Pool

import numpy as np
import torch
import yaml

from src.physics import energie, norme_L
from src.train import creer_modele


def infini_si_nan(a):
    # un modèle qui explose finit en NaN, je le compte comme une erreur infinie
    return np.where(np.isnan(a), np.inf, a)


def erreur_relative(pred, vrai):
    erreur = np.linalg.norm(pred - vrai, axis=-1) / np.linalg.norm(vrai, axis=-1)
    return infini_si_nan(erreur)


def temps_valide(erreur, dt):
    trop = erreur > 0.1
    horizon = (erreur.shape[1] - 1) * dt
    # argmax renvoie 0 quand l'erreur reste sous 10 %, d'où le test avec any
    return np.where(trop.any(axis=1), trop.argmax(axis=1) * dt, horizon)


def derive_relative(q):
    # q vaut E ou |L|, qui devraient rester à leur valeur de départ
    return infini_si_nan(np.abs(q / q[:, :1] - 1))


def compter_retournements(w2):
    # je compte un passage de +0.5 à -0.5 (ou l'inverse), pas chaque petit changement de signe
    cote = np.sign(w2[np.abs(w2) > 0.5])
    return np.sum(cote[1:] != cote[:-1])


def evaluer(pred, vrai, I, dt):
    I = I[:, None, :]
    erreur = erreur_relative(pred, vrai)
    derive_E = derive_relative(energie(pred, I))
    derive_L = derive_relative(norme_L(pred, I))
    mesures = {"temps_valide": temps_valide(erreur, dt)}
    for t in [1, 10, 50, 100]:
        mesures[f"erreur_{t}s"] = erreur[:, round(t / dt)]
    mesures["derive_E"] = derive_E[:, -1]
    mesures["derive_L"] = derive_L[:, -1]
    # avec dissipation, la vraie énergie baisse : il faut comparer à cette colonne, pas à zéro
    mesures["derive_E_vrai"] = derive_relative(energie(vrai, I))[:, -1]
    mesures["retournements_pred"] = np.array([compter_retournements(w[:, 1]) for w in pred])
    mesures["retournements_vrai"] = np.array([compter_retournements(w[:, 1]) for w in vrai])
    return mesures, erreur, derive_E


def predire(dossier, cfg, vrai, I, dt):
    I = torch.tensor(I, dtype=torch.float32)
    # je pars toujours de l'état propre, même si le modèle a appris sur du bruit
    x0 = torch.tensor(vrai[:, 0], dtype=torch.float32)
    # best.pt contient aussi la moyenne et l'écart-type des inerties d'entraînement
    modele = creer_modele(cfg, I)
    modele.load_state_dict(torch.load(f"{dossier}/best.pt"))
    with torch.no_grad():
        pred = modele.rollout(x0, I, vrai.shape[1] - 1, dt)
    return pred.double().numpy()


def evaluer_run(dossier, ensemble):
    with open(f"{dossier}/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(f"{dossier}/infos.json") as f:
        infos = json.load(f)
    d = np.load(cfg["donnees"])
    choix = d[ensemble]
    vrai, I, famille, dt = d["omega"][choix], d["inerties"][choix], d["famille"][choix], float(d["dt"])
    # seul le jeu avec plusieurs satellites a des zones
    zone = d["zone"][choix] if "zone" in d else [""] * len(choix)
    mesures, erreur, derive_E = evaluer(predire(dossier, cfg, vrai, I, dt), vrai, I, dt)

    lignes = []
    for i in range(len(choix)):
        ligne = {"run": os.path.basename(os.path.normpath(dossier)), "ensemble": ensemble}
        ligne.update({cle: cfg[cle] for cle in ["modele", "seed", "sigma", "K", "n_train"]})
        ligne.update({cle: infos[cle] for cle in ["n_params", "duree_s"]})
        ligne["trajectoire"] = choix[i]
        ligne["famille"] = famille[i]
        ligne["zone"] = zone[i]
        # |a| + |b| n'a de sens que pour un départ (a, 1, b)
        ligne["distance"] = abs(vrai[i, 0, 0]) + abs(vrai[i, 0, 2]) if famille[i] == 0 else ""
        ligne.update({cle: valeurs[i] for cle, valeurs in mesures.items()})
        lignes.append(ligne)
    return lignes, np.median(erreur, axis=0), np.median(derive_E, axis=0), dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dossiers", nargs="+")
    p.add_argument("--experience", required=True)
    # val sert à essayer ce script sans regarder le test
    p.add_argument("--ensemble", choices=["test", "val"], default="test")
    options = p.parse_args()

    finis = []
    for dossier in options.dossiers:
        # best.pt existe avant la fin de l'entraînement, infos.json seulement après
        if os.path.exists(f"{dossier}/infos.json"):
            finis.append(dossier)
        else:
            print(dossier, "n'est pas fini, je le saute")

    # 6 évaluations en parallèle, le hamiltonien est lent à dérouler
    with Pool(6, torch.set_num_threads, (1,)) as pool:
        sorties = pool.starmap(evaluer_run, [(dossier, options.ensemble) for dossier in finis], chunksize=1)

    lignes, runs, erreurs, derives = [], [], [], []
    for lignes_run, erreur, derive_E, dt in sorties:
        lignes += lignes_run
        runs.append(lignes_run[0]["run"])
        erreurs.append(erreur)
        derives.append(derive_E)
        moyenne = np.mean([ligne["temps_valide"] for ligne in lignes_run])
        print(f"{runs[-1]} : temps valide moyen {moyenne:.1f} s sur {len(lignes_run)} trajectoires")

    sortie = f"resultats/{options.experience}"
    with open(f"{sortie}.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, lignes[0].keys())
        table.writeheader()
        table.writerows(lignes)
    np.savez(f"{sortie}.npz", runs=runs, temps=np.arange(len(erreurs[0])) * dt,
             erreur_mediane=erreurs, derive_E_mediane=derives)


if __name__ == "__main__":
    main()
