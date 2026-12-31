import csv
import glob
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# usage : python -m src.plots test
# tout vient de resultats/, je n'écris aucun chiffre à la main

matplotlib.use("Agg")  # j'écris des fichiers, pas besoin de fenêtre

BLEU, ORANGE, ROUGE = "#0050d8", "#ff8c00", "#e0101a"
# une couleur par famille, le trait distingue les trois versions du MLP
MODELES = {
    "hnn": ("Réseau hamiltonien", BLEU, "-", "o"),
    "node": ("Neural ODE", ORANGE, "-", "s"),
    "mlpK1": ("MLP, 1 pas", ROUGE, "-", "v"),
    "mlplong": ("MLP, 1 pas, long", ROUGE, "--", "^"),
    "mlpK20": ("MLP, 20 pas", ROUGE, ":", "D"),
}
# les figures en fonction du temps restent lisibles avec trois courbes
PRINCIPAUX = ["hnn", "node", "mlpK1"]
# dans la recherche, un modèle est repéré par son nom et son K
NOMS_RECHERCHE = {("hnn", "20"): "hnn", ("node", "20"): "node", ("mlp", "20"): "mlpK20", ("mlp", "1"): "mlpK1"}
LARGEUR = 3.3  # largeur d'une colonne du rapport, en pouces

plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.5, "figure.constrained_layout.use": True, "savefig.bbox": "tight", "pdf.fonttype": 42})


# ---------- lecture ----------

def lire(nom):
    with open(f"resultats/{nom}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def modele_de(run):
    # les dossiers s'appellent <expérience>_<modèle>_..._seed<n>
    return run.split("_")[1]


def garder(lignes, **conditions):
    return [ligne for ligne in lignes if all(ligne[cle] == str(v) for cle, v in conditions.items())]


def du_modele(lignes, modele):
    return [ligne for ligne in lignes if modele_de(ligne["run"]) == modele]


def stat(lignes, cle, resume=np.mean):
    # je résume d'abord chaque run sur ses trajectoires, puis moyenne et écart-type entre seeds
    runs = {}
    for ligne in lignes:
        runs.setdefault(ligne["run"], []).append(float(ligne[cle]))
    valeurs = [resume(v) for v in runs.values()]
    return np.mean(valeurs), np.std(valeurs, ddof=1)


# ---------- figures ----------

def sauver(fig, nom):
    fig.savefig(f"figs/{nom}.pdf")
    plt.close(fig)
    print(f"figs/{nom}.pdf")


def legende(fig, ax, colonnes=2):
    # au-dessus des axes, pour ne jamais cacher une courbe
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=colonnes)


def fig_e1():
    d = np.load("resultats/e1.npz")
    K = np.array([int(run.split("_")[1][1:]) for run in d["runs"]])
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.1))
    # d'autres couleurs que celles des modèles : ici c'est toujours le même MLP
    for k, couleur, trait in [(1, "#00893e", "-"), (5, "#7a1fd0", "--"), (20, "black", ":")]:
        # moyenne géométrique entre seeds, adaptée à l'échelle log ; je saute t = 0 où l'erreur est nulle
        erreur = np.exp(np.log(d["erreur_mediane"][K == k][:, 1:]).mean(axis=0))
        ax.plot(d["temps"][1:], erreur, color=couleur, linestyle=trait, label=f"K = {k}")
    ax.axhline(0.1, color=ROUGE, linewidth=0.8)
    ax.text(100, 0.11, "seuil de 10 %", color=ROUGE, ha="right", va="bottom", fontsize=7)
    ax.set_yscale("log")
    ax.set_xlabel("temps (s)")
    ax.set_ylabel("erreur relative médiane")
    legende(fig, ax, 3)
    sauver(fig, "e1_horizon")


def fig_exemple():
    d = np.load("resultats/exemple_e2.npz")
    fig, axes = plt.subplots(3, 1, figsize=(LARGEUR, 3.2), sharex=True, sharey=True)
    for ax, m in zip(axes, PRINCIPAUX):
        nom, couleur = MODELES[m][:2]
        ax.plot(d["temps"], d["vrai"][:, 1], color="black", linewidth=2.2)
        ax.plot(d["temps"], d[m][:, 1], color=couleur, linewidth=1.1)
        ax.set_title(nom, color=couleur, fontsize=8, loc="left", pad=2)
        ax.set_ylim(-1.6, 1.6)
    axes[1].set_ylabel(r"$\omega_2$ (rad/s)")
    axes[2].set_xlabel("temps (s)")
    # la prédiction change de couleur selon le panneau, le trait fin suffit dans la légende
    axes[0].plot([], [], color="black", linewidth=2.2, label="vraie trajectoire")
    axes[0].plot([], [], color="black", linewidth=0.8, label="prédiction (trait fin, en couleur)")
    legende(fig, axes[0])
    sauver(fig, "e2_exemple")


def fig_erreur_energie():
    d = np.load("resultats/e2.npz")
    modeles = np.array([modele_de(run) for run in d["runs"]])
    fig, axes = plt.subplots(2, 1, figsize=(LARGEUR, 3.2), sharex=True)
    for ax, cle, titre in [(axes[0], "erreur_mediane", "erreur relative"),
                           (axes[1], "derive_E_mediane", "dérive d'énergie")]:
        for m in PRINCIPAUX:
            nom, couleur, trait, _ = MODELES[m]
            # 1e-9 évite log(0) quand l'énergie n'a pas encore bougé
            y = np.exp(np.log(d[cle][modeles == m][:, 1:] + 1e-9).mean(axis=0))
            ax.plot(d["temps"][1:], y, color=couleur, linestyle=trait, label=nom)
        ax.set_yscale("log")
        ax.set_ylabel(titre)
    axes[0].axhline(0.1, color="black", linewidth=0.8)
    axes[1].set_xlabel("temps (s)")
    legende(fig, axes[0], 3)
    sauver(fig, "e2_erreur_energie")


def fig_conditions(nom, lignes, cle, valeurs, titre_x, repere):
    # sert pour le bruit (E3) et pour la taille du jeu (E5a) : temps valide selon une condition
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.2))
    x = np.arange(len(valeurs))
    for i, (m, (label, couleur, trait, marque)) in enumerate(MODELES.items()):
        points = [(k, *stat(choix, "temps_valide")) for k, v in enumerate(valeurs)
                  if (choix := garder(du_modele(lignes, m), **{cle: v}))]
        k, moyenne, ecart = map(np.array, zip(*points))
        # je décale un peu les modèles pour que les barres d'erreur ne se cachent pas
        ax.errorbar(k + 0.05 * (i - 2), moyenne, yerr=ecart, color=couleur, linestyle=trait, marker=marque,
                    markersize=4, capsize=2, label=label)
    t = [np.mean([float(r["temps_valide_moyen"]) for r in garder(repere, **{cle: v})]) for v in valeurs]
    ax.plot(x, t, color="black", linestyle="-.", linewidth=1, label="Régression (repère)")
    ax.set_xticks(x, [str(v).replace(".", ",") if float(v) else "0" for v in valeurs])
    ax.set_ylim(0, 105)
    ax.set_xlabel(titre_x)
    ax.set_ylabel("temps valide (s)")
    legende(fig, ax)
    sauver(fig, nom)


def fig_apprentissage():
    e2 = lire("e2")
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.2))
    for m, (nom, couleur, trait, _) in MODELES.items():
        y = []
        for chemin in sorted(glob.glob(f"resultats/courbes/e2_{m}_seed*.csv")):
            with open(chemin) as f:
                points = [(int(l["iteration"]), float(l["temps_valide"])) for l in csv.DictReader(f)
                          if l["temps_valide"]]
            y.append([t for _, t in points])
        iterations = np.array([i for i, _ in points])
        # en temps de calcul et pas en itérations : une itération ne coûte pas pareil selon le modèle
        minutes = iterations / iterations[-1] * stat(du_modele(e2, m), "duree_s")[0] / 60
        ax.plot(minutes, np.mean(y, axis=0), color=couleur, linestyle=trait, label=nom)
        ax.fill_between(minutes, np.min(y, axis=0), np.max(y, axis=0), color=couleur, alpha=0.2, linewidth=0)
    ax.set_xscale("log")
    ax.set_ylim(0, 105)
    ax.set_xlabel("temps d'entraînement (min, un cœur de calcul)")
    ax.set_ylabel("temps valide, validation (s)")
    legende(fig, ax)
    sauver(fig, "e2_apprentissage")


# ---------- tableaux ----------

def nombre(x, decimales=1):
    return f"{x:.{decimales}f}".replace(".", ",")


def avec_ecart(moyenne_ecart):
    return f"{nombre(moyenne_ecart[0])} $\\pm$ {nombre(moyenne_ecart[1])}"


def pourcent(x):
    return "< 0,01" if 100 * x < 0.01 else nombre(100 * x, 2)


def entier(x):
    return f"{int(x):,}".replace(",", "\\,")


def tableau(nom, entete, groupes):
    # un groupe de lignes par bloc, séparés par un trait
    blocs = ["\n".join(" & ".join(ligne) + r" \\" for ligne in groupe) for groupe in groupes]
    texte = "\n".join([r"\begin{tabular}{l" + "r" * (len(entete) - 1) + "}", r"\toprule",
                       " & ".join(entete) + r" \\", r"\midrule", "\n\\midrule\n".join(blocs),
                       r"\bottomrule", r"\end{tabular}"])
    with open(f"rapport/tables/{nom}.tex", "w", encoding="utf-8", newline="\n") as f:
        f.write(texte + "\n")
    print(f"rapport/tables/{nom}.tex")


def tab_e2(ensemble):
    lignes, large = lire("e2"), lire("e2_large")
    for l in lignes + large:
        l["ecart_retournements"] = abs(int(l["retournements_pred"]) - int(l["retournements_vrai"]))
    # le MLP large vient de l'étude, je l'ai choisi sur la validation
    versions = [(nom, du_modele(lignes, m)) for m, (nom, *_) in MODELES.items()]
    versions.append(("MLP, 1 pas, large", large))
    reseaux = []
    for nom, choix in versions:
        reseaux.append([nom, entier(choix[0]["n_params"]), nombre(stat(choix, "duree_s")[0] / 60),
                        avec_ecart(stat(choix, "temps_valide")),
                        pourcent(stat(choix, "derive_E", np.median)[0]),
                        pourcent(stat(choix, "derive_L", np.median)[0]),
                        nombre(stat(choix, "ecart_retournements")[0])])
    r = garder(lire(f"regression_base_d2_I0_{ensemble}"), n_train=700, sigma=0.0)[0]
    repere = [["Régression (repère)", r["n_coefs"], "< 0,1", nombre(float(r["temps_valide_moyen"])),
               pourcent(float(r["derive_E_mediane"])), pourcent(float(r["derive_L_mediane"])), "--"]]
    tableau("e2", ["Modèle", "Paramètres", "Durée (min)", "Temps valide (s)", "Dérive $E$ (\\%)",
                   "Dérive $|L|$ (\\%)", "Retournements"], [reseaux, repere])


def tab_e4(ensemble):
    lignes = lire("e4")
    # la validation n'a qu'une zone, le test en a trois
    zones = [z for z in ["entrainement", "interpolation", "extrapolation"] if garder(lignes, zone=z)]
    noms = {"entrainement": "Entraînement", "interpolation": "Interpolation", "extrapolation": "Extrapolation"}
    reseaux = [[nom] + [avec_ecart(stat(garder(du_modele(lignes, m), zone=z), "temps_valide")) for z in zones]
               for m, (nom, *_) in MODELES.items()]
    r = garder(lire(f"regression_inerties_d2_I3_{ensemble}"), n_train=700, sigma=0.0)
    repere = [["Régression (repère)"] + [nombre(float(garder(r, zone=z)[0]["temps_valide_moyen"])) for z in zones]]
    tableau("e4", ["Modèle"] + [noms[z] for z in zones], [reseaux, repere])


def tab_dissipation(ensemble):
    lignes = lire("dissipation")
    # le réseau avec freinage n'existe que pour ce cas, il n'est donc pas dans MODELES
    noms = {"hnndiss": "Hamiltonien avec freinage"} | {m: nom for m, (nom, *_) in MODELES.items()}
    reseaux = [[nom, avec_ecart(stat(du_modele(lignes, m), "temps_valide")),
                pourcent(stat(du_modele(lignes, m), "derive_E", np.median)[0])] for m, nom in noms.items()]
    r = garder(lire(f"regression_dissipation_d3_I0_{ensemble}"), n_train=700, sigma=0.0)[0]
    reperes = [["Régression (repère)", nombre(float(r["temps_valide_moyen"])), pourcent(float(r["derive_E_mediane"]))],
               ["Vraie trajectoire", "--", pourcent(stat(lignes, "derive_E_vrai", np.median)[0])]]
    tableau("dissipation", ["Modèle", "Temps valide (s)", "Variation de $E$ (\\%)"], [reseaux, reperes])


def tab_gru(ensemble):
    lignes = garder(lire(f"observer_{ensemble}"), zone="entrainement")
    sigmas = ["0.001", "0.01", "0.05"]

    def ligne(nom, debut):
        cases = []
        for s in sigmas:
            v = [float(l["temps_valide_moyen"]) for l in lignes if l["methode"].startswith(debut) and l["sigma"] == s]
            cases.append(avec_ecart((np.mean(v), np.std(v, ddof=1))) if len(v) > 1 else nombre(v[0]))
        return [nom] + cases

    tableau("gru", ["Bruit (rad/s)"] + [s.replace(".", ",") for s in sigmas],
            [[ligne("GRU + MLP", "gru"), ligne("GRU + MLP, fiche ajustée", "ajuste")],
             [ligne("Régression simple", "regression"), ligne("Ajustement des équations", "calage")]])


def tab_recherche():
    configs, lignes = lire("recherche_150"), []
    for c in lire("choix_reglages"):
        scores = [float(l["temps_valide_150"]) for l in garder(configs, modele=c["modele"], K=c["K"])]
        lignes.append([MODELES[NOMS_RECHERCHE[c["modele"], c["K"]]][0], nombre(float(c["lr"]), 4),
                       f"{c['profondeur']} $\\times$ {c['largeur']}", c["activation"],
                       nombre(float(c["temps_valide_150"])), nombre(np.median(scores)), nombre(min(scores))])
    tableau("recherche", ["Modèle", "LR", "Couches", "Activ.", "Retenu", "Médian", "Pire"], [lignes])


def tab_emissions():
    # CodeCarbon écrit une ligne par job, dans l'ordre où je les ai lancés
    jobs = [("Essais et études", "test"), ("Essais et études", "essai_modeles"), ("Essais et études", "etudes"),
            ("Recherche", "recherche"), ("Essais et études", "complement"), ("Lot final", "final"), ("Avec freinage", "dissipatif")]
    postes = {}
    for (poste, lot), mesure in zip(jobs, lire("emissions")):
        with open(f"lots/{lot}.txt", encoding="utf-8") as f:
            n = len(f.readlines())
        valeurs = [n, float(mesure["duration"]) / 3600, float(mesure["energy_consumed"]), 1000 * float(mesure["emissions"])]
        postes[poste] = np.add(postes.get(poste, 0), valeurs)

    def ligne(nom, v):
        return [nom, entier(v[0]), nombre(v[1]), nombre(v[2], 3), nombre(v[3])]

    tableau("emissions", ["Calculs", "Entr.", "Durée (h)", "Énergie (kWh)", "CO$_2$eq (g)"],
            [[ligne(nom, v) for nom, v in postes.items()], [ligne("Total", sum(postes.values()))]])


def main():
    ensemble = sys.argv[1]
    os.makedirs("figs", exist_ok=True)
    os.makedirs("rapport/tables", exist_ok=True)
    e2 = lire("e2")
    repere = lire(f"regression_base_d2_I0_{ensemble}")

    fig_e1()
    fig_exemple()
    fig_erreur_energie()
    fig_conditions("e3_bruit", e2 + lire("e3"), "sigma", [0.0, 0.001, 0.01, 0.05],
                   "bruit des données d'entraînement (rad/s)", garder(repere, n_train=700))
    fig_conditions("e5a_taille", e2 + lire("e5a"), "n_train", [50, 200, 700],
                   "nombre de trajectoires d'entraînement", garder(repere, sigma=0.0))
    fig_apprentissage()

    tab_e2(ensemble)
    tab_e4(ensemble)
    tab_dissipation(ensemble)
    tab_recherche()
    tab_emissions()
    tab_gru(ensemble)  # en dernier, car le GRU finit après les autres


if __name__ == "__main__":
    main()
