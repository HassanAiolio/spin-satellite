import argparse
import csv

import matplotlib.pyplot as plt
import yaml

# exemple : python -m scripts.fig_courbes runs/a runs/b --sortie figs/courbes.png
COULEURS = ["#0050d8", "#e0101a", "#ff8c00", "#00893e"]
NOMS = {"mlp": "MLP", "node": "Neural ODE", "hnn": "Réseau hamiltonien"}

p = argparse.ArgumentParser()
p.add_argument("dossiers", nargs="+")
p.add_argument("--sortie", required=True)
options = p.parse_args()

fig, (ax_perte, ax_temps) = plt.subplots(1, 2, figsize=(11, 4))
for dossier, couleur in zip(options.dossiers, COULEURS):
    with open(f"{dossier}/courbes.csv") as f:
        lignes = list(csv.DictReader(f))
    with open(f"{dossier}/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    nom = f"{NOMS[cfg['modele']]}, entraîné sur {cfg['K']} pas"
    # perte est écrite toutes les 100 itérations, temps_valide seulement toutes les 500
    for ax, cle in [(ax_perte, "perte"), (ax_temps, "temps_valide")]:
        points = [(int(ligne["iteration"]), float(ligne[cle])) for ligne in lignes if ligne[cle]]
        ax.plot(*zip(*points), color=couleur, linewidth=2, label=nom)

# la perte passe de 1e-1 à 1e-6 : sans échelle log, on ne voit qu'une ligne plate
ax_perte.set_yscale("log")
ax_perte.set_ylabel("Erreur d'entraînement (échelle log)")
ax_temps.set_ylabel("Durée de bonne prédiction (s)")
for ax in (ax_perte, ax_temps):
    ax.set_xlabel("Itération d'entraînement")
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(*ax_perte.get_legend_handles_labels(), loc="upper center", ncols=4, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(options.sortie, dpi=150)
