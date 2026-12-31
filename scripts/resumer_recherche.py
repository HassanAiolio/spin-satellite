import csv
import glob
import json
import os

import yaml

# seulement des chiffres de validation, le test ne sert pas à choisir les réglages
lignes = []
dossiers = sorted(glob.glob("runs/recherche_*"))
for dossier in dossiers:
    if not os.path.exists(f"{dossier}/infos.json"):
        continue
    with open(f"{dossier}/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(f"{dossier}/infos.json") as f:
        infos = json.load(f)
    lignes.append({"modele": cfg["modele"], "K": cfg["K"], "config": int(dossier[-2:]),
                   **{cle: cfg[cle] for cle in ["lr", "largeur", "profondeur", "activation"]},
                   "n_params": infos["n_params"],
                   "temps_valide_val": round(infos["temps_valide_val"], 2),
                   "duree_s": round(infos["duree_s"], 1)})

# par modèle et par K, puis du meilleur au moins bon
lignes.sort(key=lambda ligne: (ligne["modele"], ligne["K"], -ligne["temps_valide_val"]))
print(len(lignes), "runs finis sur", len(dossiers), "commencés")
if lignes:
    with open("resultats/recherche.csv", "w", newline="") as f:
        table = csv.DictWriter(f, lignes[0].keys())
        table.writeheader()
        table.writerows(lignes)
    print(open("resultats/recherche.csv").read())
