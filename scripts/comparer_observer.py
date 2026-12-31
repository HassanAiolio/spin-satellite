import argparse
import csv
import os
from functools import partial
from multiprocessing import Pool

import numpy as np
import torch
import yaml

from src.evaluate import erreur_relative, temps_valide
from src.models.gru import Observateur
from src.physics import rk4_step
from src.train_obs import couper

N_OBS = 400
FENETRE = 20
SIGMAS = [0.001, 0.01, 0.05]


def produits(w):
    # les trois produits des équations d'Euler
    return np.stack([w[..., 1] * w[..., 2], w[..., 0] * w[..., 2], w[..., 0] * w[..., 1]], axis=-1)


def derouler(x0, a, n_pas, dt):
    def f(w):
        return a * produits(w)

    etats = [x0]
    with np.errstate(all="ignore"):
        for _ in range(n_pas):
            etats.append(rk4_step(f, etats[-1], dt))
    return np.stack(etats, axis=1)


def regression(mesures, dt):
    # un coefficient par axe et par satellite, avec des intégrales sur 20 pas comme dans regression.py
    p = produits(mesures)
    aire = np.cumsum((p[:, 1:] + p[:, :-1]) / 2 * dt, axis=1)
    X = np.diff(aire[:, ::FENETRE], axis=1)
    Y = np.diff(mesures[:, 1::FENETRE], axis=1)
    return (X * Y).sum(axis=1) / (X * X).sum(axis=1)


def calage(mesures, a, dt, derouler=derouler):
    # je cherche le départ et les 3 nombres du satellite dont la trajectoire colle le mieux aux mesures
    # derouler vaut les équations d'Euler, ou le MLP appris pour ajuster la fiche du GRU
    p = np.concatenate([mesures[:, 0], a], axis=1)
    N, eps = len(p), 1e-6

    def ecarts(p, n):
        r = derouler(p[:, :3], p[:, 3:], n - 1, dt) - mesures[:, :n]
        return np.clip(np.nan_to_num(r.reshape(N, -1), nan=1e3), -1e3, 1e3)

    # je commence sur 5 s, sinon le calage peut partir dans une mauvaise solution
    for n in [100, 200, N_OBS]:
        r = ecarts(p, n)
        frein = np.full(N, 1e-3)
        for _ in range(15):
            J = np.stack([(ecarts(p + eps * np.eye(6)[k], n) - r) / eps for k in range(6)], axis=2)
            H = np.einsum("nti,ntj->nij", J, J)
            g = np.einsum("nti,nt->ni", J, r)
            # Levenberg-Marquardt : le frein raccourcit le pas quand le dernier essai a raté
            H += (frein[:, None] * np.einsum("nii->ni", H) + 1e-9)[:, :, None] * np.eye(6)
            essai = p - np.linalg.solve(H, g[..., None])[..., 0]
            r_essai = ecarts(essai, n)
            mieux = (r_essai**2).sum(axis=1) < (r**2).sum(axis=1)
            p[mieux], r[mieux] = essai[mieux], r_essai[mieux]
            frein = np.clip(np.where(mieux, frein / 5, frein * 5), 1e-9, 1e6)
    return p[:, :3], p[:, 3:]


def charger_gru(dossier):
    with open(f"{dossier}/config.yaml", encoding="utf-8") as f:
        modele = Observateur(yaml.safe_load(f)["largeur"])
    modele.load_state_dict(torch.load(f"{dossier}/best.pt"))
    # en float64, sinon les petites différences du calage se perdent dans les arrondis
    return modele.double()


def derouler_mlp(modele, x0, fiche, n_pas, dt):
    return modele.mlp.rollout(torch.tensor(x0), torch.tensor(fiche), n_pas, dt).numpy()


def juger(pred, vrai, dt):
    return temps_valide(erreur_relative(pred, vrai), dt)


def juger_gru(dossier, omega, dt):
    torch.set_grad_enabled(False)
    modele, nom, resultats = charger_gru(dossier), os.path.basename(os.path.normpath(dossier)), []
    # chaque GRU est testé sur les trois bruits, avec les mêmes mesures que les méthodes classiques
    for sigma in SIGMAS:
        mesures, vrai = couper(omega, N_OBS, sigma)
        x0, fiche = [t.numpy() for t in modele.lire(torch.tensor(mesures))]
        resultats.append((nom, sigma, juger(derouler_mlp(modele, x0, fiche, vrai.shape[1] - 1, dt), vrai, dt)))
        # les poids ne bougent pas, j'ajuste seulement le départ et la fiche sur les 20 s observées
        x0, fiche = calage(mesures, fiche, dt, partial(derouler_mlp, modele))
        pred = derouler_mlp(modele, x0, fiche, omega.shape[1] - 1, dt)[:, N_OBS - 1:]
        resultats.append((f"ajuste_{nom}", sigma, juger(pred, vrai, dt)))
    return resultats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dossiers", nargs="*")
    p.add_argument("--ensemble", choices=["test", "val"], default="test")
    o = p.parse_args()

    d = np.load("data/inerties.npz")
    choix, dt = d[o.ensemble], float(d["dt"])
    omega, zone = d["omega"][choix], d["zone"][choix]
    lignes = []

    def noter(methode, sigma, t):
        for z in np.unique(zone):
            m = t[zone == z]
            lignes.append({"methode": methode, "sigma": sigma, "zone": z, "n": len(m),
                           "temps_valide_moyen": round(m.mean(), 1),
                           "temps_valide_median": round(np.median(m), 1)})

    for sigma in SIGMAS:
        mesures, vrai = couper(omega, N_OBS, sigma)
        n_pas = vrai.shape[1] - 1
        a = regression(mesures, dt)
        noter("regression", sigma, juger(derouler(mesures[:, -1], a, n_pas, dt), vrai, dt))
        x0, a = calage(mesures, a, dt)
        noter("calage", sigma, juger(derouler(x0, a, omega.shape[1] - 1, dt)[:, N_OBS - 1:], vrai, dt))

    # un processus par GRU, l'ajustement de la fiche est lent
    if o.dossiers:
        with Pool(3, torch.set_num_threads, (1,)) as pool:
            for resultats in pool.starmap(juger_gru, [(dossier, omega, dt) for dossier in o.dossiers]):
                for methode, sigma, t in resultats:
                    noter(methode, sigma, t)

    nom = f"resultats/observer_{o.ensemble}.csv"
    with open(nom, "w", newline="") as f:
        table = csv.DictWriter(f, lignes[0].keys())
        table.writeheader()
        table.writerows(lignes)
    print(open(nom).read())


if __name__ == "__main__":
    main()
