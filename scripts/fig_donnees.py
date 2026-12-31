import matplotlib.pyplot as plt
import numpy as np

d = np.load("data/base.npz")
t = np.arange(d["n_pas"] + 1) * d["dt"]
train = d["train"]
couleurs = ["#0050d8", "#e0101a", "#ff9d00"]
titres = ["famille 0 : près de l'axe 2", "famille 1 : direction au hasard"]

fig, axes = plt.subplots(3, 2, figsize=(7, 5), sharex=True, sharey=True)
for f in range(2):
    # je prends les 3 premières trajectoires d'entraînement de chaque famille
    for ligne, n in enumerate(train[d["famille"][train] == f][:3]):
        ax = axes[ligne, f]
        for i in range(3):
            ax.plot(t, d["omega"][n, :, i], color=couleurs[i], linewidth=1.2, label=rf"$\omega_{i + 1}$")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, f].set_title(titres[f], fontsize=10)
    axes[2, f].set_xlabel("temps (s)")
axes[1, 0].set_ylabel("vitesse de rotation (rad/s)")
axes[0, 0].set_xlim(0, t[-1])
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.95), ncols=3, frameon=False)
fig.savefig("figs/donnees.pdf", bbox_inches="tight")
