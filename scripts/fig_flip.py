import matplotlib.pyplot as plt
import numpy as np

from src.physics import energie, simuler

I = np.array([[1.0, 2.0, 3.0]])
W0 = np.array([[0.1, 1.0, 0.1]])
DT = 0.05
N_PAS = 2000

traj = simuler(W0, I, N_PAS, DT)
t = np.arange(N_PAS + 1) * DT

w2 = traj[0, :, 1]
k = np.where(w2[:-1] * w2[1:] < 0)[0]
# omega_2 s'annule entre deux pas, j'interpole pour trouver l'instant
instants = t[k] + DT * w2[k] / (w2[k] - w2[k + 1])
print(len(instants), "changements de signe de omega_2 (s) :", np.round(instants, 2))

E = energie(traj, I)[0]
print("dérive relative finale de l'énergie :", abs(E[-1] / E[0] - 1))

# taille d'une colonne du rapport, donc le texte garde sa vraie taille
plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(figsize=(3.3, 1.9))
couleurs = ["#0050d8", "#e0101a", "#ff8c00"]
for i in range(3):
    ax.plot(t, traj[0, :, i], color=couleurs[i], label=rf"$\omega_{i + 1}$", linewidth=1.3)
ax.axhline(0, color="black", linewidth=0.6, zorder=0)
ax.set_xlabel("temps (s)")
ax.set_ylabel("vitesse de rotation (rad/s)")
ax.set_xlim(0, t[-1])
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False)
fig.savefig("figs/intro_flip.pdf", bbox_inches="tight")
