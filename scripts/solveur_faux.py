import argparse
import csv

import numpy as np

from src.evaluate import erreur_relative, temps_valide
from src.physics import simuler

# que vaut le solveur classique si je connais mal les inerties du satellite ?
p = argparse.ArgumentParser()
p.add_argument("--jeu", choices=["base", "dissipation"], default="base")
p.add_argument("--ensemble", choices=["test", "val"], default="test")
options = p.parse_args()
ensemble = options.ensemble
sortie = f"resultats/solveur_faux_{options.jeu}_{ensemble}.csv"

# avec le jeu dissipation, le solveur ignore en plus la perte d'énergie
d = np.load(f"data/{options.jeu}.npz")
vrai, I, dt = d["omega"][d[ensemble]], d["inerties"][d[ensemble]], float(d["dt"])

with open(sortie, "w", newline="") as f:
    table = csv.writer(f)
    table.writerow(["erreur_inertie", "temps_valide_moyen", "temps_valide_median"])
    for erreur in [0, 0.001, 0.003, 0.01, 0.03, 0.1]:
        # même tirage à chaque fois, seule la taille de l'erreur change
        rng = np.random.default_rng(0)
        I_faux = I * (1 + erreur * rng.uniform(-1, 1, I.shape))
        pred = simuler(vrai[:, 0], I_faux, vrai.shape[1] - 1, dt)
        t = temps_valide(erreur_relative(pred, vrai), dt)
        table.writerow([erreur, round(t.mean(), 1), round(np.median(t), 1)])
print(open(sortie).read())
