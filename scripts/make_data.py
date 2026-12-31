import argparse
import os

import numpy as np

from src.data import decouper, tirer_inerties, tirer_omega0
from src.physics import simuler

SEED = 0
N = 1000
N_PAS = 2000
DT = 0.05
# avec cette valeur, le satellite perd environ 5 % de son énergie en 100 s
DISSIPATION = 0.001


def generer(seed, N, n_pas, dt, c=0.0):
    rng = np.random.default_rng(seed)
    w0, famille = tirer_omega0(rng, N)
    inerties = np.tile([1.0, 2.0, 3.0], (N, 1))
    train, val, test = decouper(rng, N)
    return {
        "omega": simuler(w0, inerties, n_pas, dt, c),
        "inerties": inerties,
        "famille": famille,
        "train": train,
        "val": val,
        "test": test,
        "seed": seed,
        "dt": dt,
        "n_pas": n_pas,
        "dissipation": c,
    }


def generer_inerties(seed, tailles, n_pas, dt):
    # une inertie différente par trajectoire, et le même 70 / 30 des familles dans chaque partie
    rng = np.random.default_rng(seed)
    n_train, n_val, n_test = tailles
    w0, famille, inerties, zones = [], [], [], []
    for zone, n in [("entrainement", n_train), ("entrainement", n_val), ("entrainement", n_test),
                    ("interpolation", n_test), ("extrapolation", n_test)]:
        w, fam = tirer_omega0(rng, n)
        w0.append(w)
        famille.append(fam)
        inerties.append(tirer_inerties(rng, n, zone))
        zones += [zone] * n
    inerties = np.concatenate(inerties)
    indices = np.arange(len(inerties))
    return {
        "omega": simuler(np.concatenate(w0), inerties, n_pas, dt),
        "inerties": inerties,
        "famille": np.concatenate(famille),
        "zone": np.array(zones),
        "train": indices[:n_train],
        "val": indices[n_train:n_train + n_val],
        # les trois zones de test à la suite, la colonne zone les sépare
        "test": indices[n_train + n_val:],
        "seed": seed,
        "dt": dt,
        "n_pas": n_pas,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jeu", choices=["base", "dissipation", "inerties"], required=True)
    jeu = p.parse_args().jeu
    if jeu == "inerties":
        donnees = generer_inerties(SEED, (700, 150, 150), N_PAS, DT)
    else:
        # même seed, donc mêmes départs et même découpage avec ou sans dissipation
        donnees = generer(SEED, N, N_PAS, DT, DISSIPATION if jeu == "dissipation" else 0.0)
    os.makedirs("data", exist_ok=True)
    np.savez_compressed(f"data/{jeu}.npz", **donnees)

    print("omega :", donnees["omega"].shape)
    for nom in ["train", "val", "test"]:
        idx = donnees[nom]
        n_flip = np.sum(donnees["famille"][idx] == 0)
        print(f"{nom} : {len(idx)} trajectoires, dont {n_flip} de la famille 0")
