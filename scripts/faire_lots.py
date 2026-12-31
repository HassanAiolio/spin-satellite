import csv


def lot_recherche():
    with open("configs/recherche.csv") as f:
        configs = list(csv.DictReader(f))
    # les plus gros réseaux d'abord, pour ne pas finir la nuit sur un seul run très long
    configs.sort(key=lambda c: int(c["largeur"]) * int(c["profondeur"]), reverse=True)
    commandes = []
    # le MLP est essayé avec K = 20 comme les autres, et avec K = 1 qui coûte beaucoup moins
    for modele, K in [("hnn", 20), ("node", 20), ("mlp", 20), ("mlp", 1)]:
        for c in configs:
            commandes.append(
                f"python -m src.train --config configs/{modele}.yaml --K {K} --n_iter 5000 --seed 0"
                f" --lr {c['lr']} --largeur {c['largeur']} --profondeur {c['profondeur']}"
                f" --activation {c['activation']} --groupe recherche"
                f" --sortie runs/recherche_{modele}_K{K}_c{int(c['config']):02d}")
    return commandes


def lot_etudes():
    # je change un seul réglage à la fois autour du MLP par défaut, avec 3 seeds
    essais = []
    for sigma in [0.0, 0.05]:
        for K in [40, 20, 10, 5, 1]:
            essais.append((f"K{K}_s{sigma}", f"--K {K} --sigma {sigma} --progressif 0"))
        essais.append((f"K20prog_s{sigma}", f"--K 20 --sigma {sigma} --progressif 1"))
    for largeur in [512, 256, 64, 32, 16, 8]:
        essais.append((f"largeur{largeur}", f"--K 1 --largeur {largeur}"))
    for profondeur in [6, 4, 3, 1]:
        essais.append((f"profondeur{profondeur}", f"--K 1 --profondeur {profondeur}"))
    commandes = []
    for nom, options in essais:
        for seed in [0, 1, 2]:
            commandes.append(
                f"python -m src.train --config configs/mlp.yaml {options} --n_iter 5000 --seed {seed}"
                f" --groupe etude --sortie runs/etude_{nom}_seed{seed}")
    return commandes


def lot_complement():
    # suite de l'étude : le MLP montait encore à 512 neurones, et il s'effondrait avec du bruit
    essais = [
        ("hnn", "bruit_hnn_largeur128", "--sigma 0.05 --n_iter 5000"),
        ("hnn", "bruit_hnn_largeur32", "--sigma 0.05 --largeur 32 --n_iter 5000"),
        # 0.001 rad/s, c'est à peu près le bruit d'un petit gyroscope du commerce
        ("hnn", "vraibruit_hnn", "--sigma 0.001 --n_iter 5000"),
        ("mlp", "vraibruit_K20", "--K 20 --sigma 0.001 --progressif 0 --n_iter 5000"),
        ("mlp", "vraibruit_K1", "--K 1 --sigma 0.001 --n_iter 5000"),
        ("mlp", "largeur1024", "--K 1 --largeur 1024 --n_iter 5000"),
        ("mlp", "largeur512_K5", "--K 5 --largeur 512 --n_iter 5000"),
        ("mlp", "largeur512_it50000", "--K 1 --largeur 512 --n_iter 50000"),
    ]
    for largeur in [64, 32, 16, 8]:
        essais.append(("mlp", f"bruit_largeur{largeur}",
                       f"--K 20 --sigma 0.05 --progressif 0 --largeur {largeur} --n_iter 5000"))
    commandes = []
    for modele, nom, options in essais:
        for seed in [0, 1, 2]:
            commandes.append(f"python -m src.train --config configs/{modele}.yaml {options} --seed {seed}"
                             f" --groupe etude --sortie runs/etude_{nom}_seed{seed}")
    return commandes


def lot_final():
    # le MLP long fait autant de calcul que le hamiltonien : 3000 s, donc 215 000 itérations de 14 ms
    modeles = [("hnn", "hnn", 10000), ("node", "node", 10000), ("mlpK20", "mlp_K20", 10000),
               ("mlpK1", "mlp_K1", 10000), ("mlplong", "mlp_K1", 215000)]
    # les expériences les moins importantes à la fin, au cas où le temps manque
    experiences = [("e2", "", "")]
    experiences += [("e3", f"_s{sigma}", f"--sigma {sigma}") for sigma in [0.05, 0.001, 0.01]]
    experiences += [("e4", "", "--donnees data/inerties.npz --cond_I 1"),
                    ("dissipation", "", "--donnees data/dissipation.npz")]
    experiences += [("e5a", f"_n{n}", f"--n_train {n}") for n in [50, 200]]
    commandes = []
    for groupe, suffixe, options in experiences:
        for modele, config, n_iter in modeles:
            # avec du bruit, K = 1 s'effondre déjà dans l'étude, je n'y mets pas la version longue
            if groupe == "e3" and modele == "mlplong":
                continue
            # la seed 0 a servi à choisir les réglages
            for seed in [1, 2, 3]:
                commandes.append(" ".join(
                    f"python -m src.train --config configs/final_{config}.yaml {options} --n_iter {n_iter}"
                    f" --seed {seed} --groupe {groupe}"
                    f" --sortie runs/{groupe}_{modele}{suffixe}_seed{seed}".split()))
        if groupe == "e4":
            # l'ouverture avec le GRU, sur les mêmes satellites que E4
            for seed in [1, 2, 3]:
                commandes.append(f"python -m src.train_obs --config configs/gru.yaml --sigma 0.05"
                                 f" --seed {seed} --groupe gru --sortie runs/gru_s0.05_seed{seed}")
    return commandes


def ecrire(nom, commandes):
    # newline="\n" parce que bash refuse les fins de ligne de Windows
    with open(f"lots/{nom}.txt", "w", newline="\n") as f:
        f.write("\n".join(commandes) + "\n")
    print(f"lots/{nom}.txt :", len(commandes), "entrainements")


ecrire("recherche", lot_recherche())
ecrire("etudes", lot_etudes())
ecrire("complement", lot_complement())
ecrire("final", lot_final())
