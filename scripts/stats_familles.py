import csv

import numpy as np

from src.evaluate import compter_retournements
from src.physics import energie, norme_L

d = np.load("data/base.npz")
# sur l'entraînement seulement, je ne regarde pas le test
train = d["train"]
omega, I, famille = d["omega"][train], d["inerties"][train], d["famille"][train]

n_flips = np.array([compter_retournements(w[:, 1]) for w in omega])
# 2 E I2 > L^2 : omega tourne autour de l'axe 1, sinon autour de l'axe 3
axe1 = 2 * energie(omega[:, 0], I) * I[:, 1] > norme_L(omega[:, 0], I) ** 2

with open("resultats/familles.csv", "w", newline="") as f:
    table = csv.writer(f)
    table.writerow(["famille", "trajectoires", "part_axe1", "part_axe3", "retournements_median",
                    "retournements_min", "retournements_max", "part_sans_retournement"])
    for k in range(2):
        n, a = n_flips[famille == k], axe1[famille == k]
        table.writerow([k, len(n), round(a.mean(), 3), round(1 - a.mean(), 3), np.median(n),
                        n.min(), n.max(), round((n == 0).mean(), 3)])
print(open("resultats/familles.csv").read())
