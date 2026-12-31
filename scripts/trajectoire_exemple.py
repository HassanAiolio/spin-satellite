import argparse
import csv

import numpy as np
import yaml

from src.evaluate import predire

# la trajectoire montrée dans le rapport est choisie par une règle, pas à l'oeil :
# celle dont le temps valide, moyenné sur tous les modèles de E2, est au milieu du classement
p = argparse.ArgumentParser()
p.add_argument("--ensemble", choices=["test", "val"], default="test")
ensemble = p.parse_args().ensemble

temps = {}
with open("resultats/e2.csv", encoding="utf-8") as f:
    for ligne in csv.DictReader(f):
        assert ligne["ensemble"] == ensemble
        temps.setdefault(int(ligne["trajectoire"]), []).append(float(ligne["temps_valide"]))
classement = sorted(temps, key=lambda i: np.mean(temps[i]))
i = classement[len(classement) // 2]
print("trajectoire", i, "de l'ensemble", ensemble, ": temps valide moyen", round(np.mean(temps[i]), 1), "s")

d = np.load("data/base.npz")
vrai, I, dt = d["omega"][[i]], d["inerties"][[i]], float(d["dt"])
sorties = {"vrai": vrai[0], "temps": np.arange(vrai.shape[1]) * dt, "trajectoire": i}
for modele in ["hnn", "node", "mlpK1"]:
    dossier = f"runs/e2_{modele}_seed1"
    with open(f"{dossier}/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sorties[modele] = predire(dossier, cfg, vrai, I, dt)[0]
np.savez("resultats/exemple_e2.npz", **sorties)
