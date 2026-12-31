import argparse
import csv
import time
from itertools import combinations_with_replacement

import numpy as np

from src.data import ajouter_bruit
from src.evaluate import evaluer
from src.physics import rk4_step

# j'ajuste sur des morceaux de 20 pas, comme les réseaux avec K = 20
FENETRE = 20


def monomes(x, degre):
    # 1, x1, x2, x3, x1*x1, x1*x2... jusqu'au degré demandé
    termes = []
    for k in range(degre + 1):
        for c in combinations_with_replacement(range(x.shape[-1]), k):
            termes.append(np.prod(x[..., list(c)], axis=-1))
    return np.stack(termes, axis=-1)


def produits(w, I, degre, degre_I):
    # avec degre_I = 0, les inerties ne servent pas ; I3 est constant, je ne le prends pas
    a = monomes(w, degre)[..., :, None]
    b = monomes(I[..., :2], degre_I)[..., None, :]
    return (a * b).reshape(*w.shape[:-1], -1)


def ajuster(omega, I, dt, degre, degre_I):
    X, Y = [], []
    for w, inertie in zip(omega, I):
        p = produits(w, np.tile(inertie, (len(w), 1)), degre, degre_I)
        # la variation de omega sur 20 pas est l'intégrale de la pente, je l'approche par des trapèzes
        aire = np.concatenate([np.zeros((1, p.shape[1])), np.cumsum((p[1:] + p[:-1]) / 2 * dt, axis=0)])
        X.append(np.diff(aire[::FENETRE], axis=0))
        Y.append(np.diff(w[::FENETRE], axis=0))
    return np.linalg.lstsq(np.concatenate(X), np.concatenate(Y), rcond=None)[0]


def predire(coefs, x0, I, n_pas, dt, degre, degre_I):
    def f(w):
        return produits(w, I, degre, degre_I) @ coefs

    etats = [x0]
    # une régression qui explose finit en NaN, evaluer la compte comme une erreur infinie
    with np.errstate(all="ignore"):
        for _ in range(n_pas):
            etats.append(rk4_step(f, etats[-1], dt))
    return np.stack(etats, axis=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jeu", choices=["base", "dissipation", "inerties"], default="base")
    p.add_argument("--degre", type=int, default=2)
    p.add_argument("--degre_I", type=int, default=0)
    p.add_argument("--ensemble", choices=["test", "val"], default="test")
    o = p.parse_args()

    d = np.load(f"data/{o.jeu}.npz")
    train, choix, dt = d["train"], d[o.ensemble], float(d["dt"])
    omega, I = d["omega"], d["inerties"]
    zone = d["zone"][choix] if "zone" in d else np.array([""] * len(choix))
    if o.degre_I > 0:
        # même normalisation que pour les réseaux, calculée sur l'entraînement
        ecart = I[train].std(axis=0)
        ecart[ecart < 1e-6] = 1
        I_norme = (I - I[train].mean(axis=0)) / ecart
    else:
        I_norme = I

    # mêmes seeds de bruit que pour les réseaux du lot final
    essais = [(n, 0.0, 1) for n in [50, 200, 700]]
    essais += [(700, sigma, seed) for sigma in [0.001, 0.01, 0.05] for seed in [1, 2, 3]]
    lignes = []
    for n, sigma, seed in essais:
        debut = time.time()
        bruite = ajouter_bruit(omega[train[:n]], sigma, seed)
        coefs = ajuster(bruite, I_norme[train[:n]], dt, o.degre, o.degre_I)
        duree = time.time() - debut
        vrai = omega[choix]
        pred = predire(coefs, vrai[:, 0], I_norme[choix], vrai.shape[1] - 1, dt, o.degre, o.degre_I)
        with np.errstate(all="ignore"):
            mesures = evaluer(pred, vrai, I[choix], dt)[0]
        for z in np.unique(zone):
            m = {cle: v[zone == z] for cle, v in mesures.items()}
            lignes.append({"jeu": o.jeu, "degre": o.degre, "degre_I": o.degre_I, "n_train": n,
                           "sigma": sigma, "seed": seed, "zone": z, "n_coefs": coefs.size,
                           "temps_valide_moyen": round(m["temps_valide"].mean(), 1),
                           "temps_valide_median": round(np.median(m["temps_valide"]), 1),
                           "derive_E_mediane": f"{np.median(m['derive_E']):.2g}",
                           "derive_L_mediane": f"{np.median(m['derive_L']):.2g}",
                           "duree_s": round(duree, 2)})

    nom = f"resultats/regression_{o.jeu}_d{o.degre}_I{o.degre_I}_{o.ensemble}.csv"
    with open(nom, "w", newline="") as f:
        table = csv.DictWriter(f, lignes[0].keys())
        table.writeheader()
        table.writerows(lignes)
    print(open(nom).read())


if __name__ == "__main__":
    main()
