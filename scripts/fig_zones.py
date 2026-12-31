import matplotlib.pyplot as plt
import numpy as np

d = np.load("data/inerties.npz")
I, zone = d["inerties"], d["zone"]
test = d["test"]
groupes = [
    ("entraînement (700 satellites)", d["train"], "#0050d8", "o"),
    ("test, interpolation (150)", test[zone[test] == "interpolation"], "#ff8c00", "s"),
    ("test, extrapolation (150)", test[zone[test] == "extrapolation"], "#e0101a", "^"),
]

fig, ax = plt.subplots(figsize=(6, 4.2))
for nom, idx, couleur, forme in groupes:
    ax.scatter(I[idx, 0], I[idx, 1], s=14, color=couleur, marker=forme, linewidths=0, label=nom)
# sous cette droite, aucun solide réel n'existe
x = np.array([0.34, 0.42])
ax.plot(x, 1 - x, color="black", linewidth=1.2, linestyle="--", label=r"limite physique $I_1 + I_2 = I_3$")
ax.set_xlabel(r"$I_1 / I_3$")
ax.set_ylabel(r"$I_2 / I_3$")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=9)
fig.savefig("figs/zones_inerties.pdf", bbox_inches="tight")
