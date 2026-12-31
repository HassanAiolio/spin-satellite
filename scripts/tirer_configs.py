import csv

import numpy as np


def tirer(seed):
    rng = np.random.default_rng(seed)
    # chaque valeur sort le même nombre de fois, je mélange seulement les combinaisons
    largeurs = rng.permutation(np.repeat([32, 64, 128, 256], 4))
    profondeurs = rng.permutation(np.repeat([1, 2, 3, 4], 4))
    softplus = rng.permutation(np.repeat([0, 1], 8))
    # je coupe [3e-4, 1e-2] en 16 tranches égales en log et je tire un learning rate par tranche
    tranches = (rng.permutation(16) + rng.random(16)) / 16
    lrs = 3e-4 * (1e-2 / 3e-4) ** tranches
    return lrs, largeurs, profondeurs, softplus


def correlation_max(tirage):
    lrs, largeurs, profondeurs, softplus = tirage
    c = np.corrcoef([np.log(lrs), np.log(largeurs), profondeurs, softplus])
    return np.max(np.abs(c - np.eye(4)))


# je garde le tirage où les réglages sont le moins liés entre eux : si tous les réseaux larges
# avaient un grand learning rate, je ne saurais pas lequel des deux explique le résultat
tirages = [tirer(seed) for seed in range(1000)]
lrs, largeurs, profondeurs, softplus = min(tirages, key=correlation_max)

# la configuration 0 est celle de mes premiers essais
configs = [[0, 0.003, 128, 2, "tanh"]]
for i in range(16):
    configs.append([i + 1, float(f"{lrs[i]:.3g}"), largeurs[i], profondeurs[i],
                    "softplus" if softplus[i] else "tanh"])

with open("configs/recherche.csv", "w", newline="") as f:
    table = csv.writer(f, lineterminator="\n")
    table.writerow(["config", "lr", "largeur", "profondeur", "activation"])
    table.writerows(configs)
print(open("configs/recherche.csv").read())
print("corrélation la plus forte entre deux réglages :",
      round(correlation_max((lrs, largeurs, profondeurs, softplus)), 3))
