import csv
import glob

import numpy as np
import yaml

# temps valide sur les 150 trajectoires de validation, pour chaque run
scores = {}
for nom in glob.glob("resultats/val_*.csv"):
    with open(nom, encoding="utf-8") as f:
        for ligne in csv.DictReader(f):
            # le test ne doit jamais servir à choisir
            assert ligne["ensemble"] == "val"
            scores.setdefault(ligne["run"], []).append(float(ligne["temps_valide"]))

with open("resultats/recherche.csv") as f:
    configs = list(csv.DictReader(f))
for c in configs:
    c["temps_valide_150"] = round(np.mean(scores[f"recherche_{c['modele']}_K{c['K']}_c{int(c['config']):02d}"]), 1)


# toutes les configurations avec leur score, pour la figure de la recherche
with open("resultats/recherche_150.csv", "w", newline="") as f:
    table = csv.DictWriter(f, configs[0].keys())
    table.writeheader()
    table.writerows(configs)


def moins_chere(groupe, seuil):
    proches = [c for c in groupe if c["temps_valide_150"] >= seuil]
    return min(proches, key=lambda c: float(c["duree_s"]))


lignes = []
for modele, K, nom in [("hnn", "20", "hnn"), ("node", "20", "node"), ("mlp", "20", "mlp_K20"), ("mlp", "1", "mlp_K1")]:
    groupe = [c for c in configs if c["modele"] == modele and c["K"] == K]
    meilleur = max(c["temps_valide_150"] for c in groupe)
    # à moins de 5 s du meilleur, l'écart peut venir de la seed, alors je prends la moins chère
    choix = moins_chere(groupe, meilleur - 5)
    # la règle prévue au départ était 10 % du meilleur, je regarde si elle donne la même chose
    choix_10 = moins_chere(groupe, 0.9 * meilleur)
    lignes.append({**choix, "meilleur_score": meilleur, "meme_choix_a_10_pourcent": int(choix is choix_10)})

    with open(f"configs/{modele}.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.update({"K": int(K), "lr": float(choix["lr"]), "largeur": int(choix["largeur"]),
                "profondeur": int(choix["profondeur"]), "activation": choix["activation"]})
    with open(f"configs/final_{nom}.yaml", "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

with open("resultats/choix_reglages.csv", "w", newline="") as f:
    table = csv.DictWriter(f, lignes[0].keys())
    table.writeheader()
    table.writerows(lignes)
print(open("resultats/choix_reglages.csv").read())
