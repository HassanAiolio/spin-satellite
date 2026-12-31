import csv
import glob
import json
import os

import numpy as np

# une ligne par essai : moyenne, minimum et maximum sur les seeds, validation seulement
essais = {}
for dossier in sorted(glob.glob("runs/etude_*")):
    if os.path.exists(f"{dossier}/infos.json"):
        with open(f"{dossier}/infos.json") as f:
            nom = os.path.basename(dossier).replace("etude_", "").rsplit("_seed", 1)[0]
            essais.setdefault(nom, []).append(json.load(f))

with open("resultats/etudes.csv", "w", newline="") as f:
    table = csv.writer(f)
    table.writerow(["essai", "n_seeds", "n_params", "temps_valide_moyen", "min", "max", "duree_s"])
    for nom, runs in essais.items():
        t = [r["temps_valide_val"] for r in runs]
        duree = np.mean([r["duree_s"] for r in runs])
        table.writerow([nom, len(runs), runs[0]["n_params"], round(np.mean(t), 1),
                        round(min(t), 1), round(max(t), 1), round(duree, 1)])
print(open("resultats/etudes.csv").read())
