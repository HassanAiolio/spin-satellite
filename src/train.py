import argparse
import csv
import json
import os
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb
import yaml
from torch.utils.tensorboard import SummaryWriter

from src.data import ajouter_bruit, tirer_batch
from src.models.hnn import HNN, HNNDissipatif
from src.models.mlp import MLP
from src.models.node import NeuralODE

# j'écris les figures dans des fichiers, sans ouvrir de fenêtre (ça plantait parfois sous Windows)
matplotlib.use("Agg")


def lire_config():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--groupe", default="essai")
    p.add_argument("--donnees")
    p.add_argument("--cond_I", type=int, choices=[0, 1])
    p.add_argument("--sigma", type=float)
    p.add_argument("--n_train", type=int)
    p.add_argument("--n_iter", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--largeur", type=int)
    p.add_argument("--profondeur", type=int)
    p.add_argument("--activation", choices=["tanh", "softplus"])
    p.add_argument("--K", type=int)
    p.add_argument("--progressif", type=int, choices=[0, 1])
    p.add_argument("--sortie")
    options = vars(p.parse_args())
    with open(options.pop("config"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # une option que je n'ai pas tapée vaut None, je garde alors la valeur du YAML
    cfg.update({cle: v for cle, v in options.items() if v is not None})
    if "sortie" not in cfg:
        cfg["sortie"] = (f"runs/{cfg['groupe']}_{cfg['modele']}_K{cfg['K']}_s{cfg['sigma']}"
                         f"_n{cfg['n_train']}_seed{cfg['seed']}")
    return cfg


def charger_donnees(cfg):
    d = np.load(cfg["donnees"])
    omega = d["omega"]
    train = d["train"][:cfg["n_train"]]
    val = d["val"]
    # les satellites qui se retournent d'abord, pour que l'image finale en montre un
    val = val[np.argsort(d["famille"][val], kind="stable")]

    def tenseur(a):
        return torch.tensor(a, dtype=torch.float32)

    x_train = tenseur(ajouter_bruit(omega[train], cfg["sigma"], cfg["seed"]))
    return (x_train, tenseur(d["inerties"][train]),
            tenseur(omega[val]), tenseur(d["inerties"][val]), float(d["dt"]))


def creer_modele(cfg, I_train):
    classes = {"mlp": MLP, "node": NeuralODE, "hnn": HNN, "hnn_dissipatif": HNNDissipatif}
    # mes premiers runs n'ont pas ces deux réglages dans leur config, d'où get
    modele = classes[cfg["modele"]](cfg["largeur"], cfg["cond_I"], cfg.get("profondeur", 2),
                                    cfg.get("activation", "tanh"))
    if cfg["cond_I"]:
        ecart = I_train.std(dim=0)
        # I3 vaut toujours 1 dans E4, je ne divise pas par un écart-type nul
        ecart[ecart < 1e-6] = 1
        modele.I_moyenne.copy_(I_train.mean(dim=0))
        modele.I_ecart.copy_(ecart)
    return modele


def calculer_perte(pred, cibles, dt):
    # je divise par dt^2 pour que la perte ne soit pas minuscule
    return ((pred - cibles) ** 2).mean() / dt**2


def temps_valide(pred, vrai, dt):
    erreur = (pred - vrai).norm(dim=-1) / vrai.norm(dim=-1)
    # nan > 0.1 est faux, donc sans cette ligne un modèle qui explose aurait 100 s
    erreur = torch.nan_to_num(erreur, nan=torch.inf)
    trop = erreur > 0.1
    horizon = (vrai.shape[1] - 1) * dt
    premier = trop.int().argmax(dim=1) * dt
    # argmax renvoie 0 quand l'erreur reste sous 10 %
    return torch.where(trop.any(dim=1), premier, horizon)


def ouvrir_wandb(cfg):
    # wandb ne lit pas .env tout seul
    if os.path.exists(".env"):
        with open(".env", encoding="utf-8-sig") as f:
            for ligne in f:
                if "=" in ligne:
                    cle, valeur = ligne.strip().split("=", 1)
                    os.environ.setdefault(cle, valeur.strip("\"'"))
    options = dict(project="spin", name=os.path.basename(cfg["sortie"]),
                   group=cfg["groupe"], config=cfg)
    try:
        return wandb.init(**options, settings=wandb.Settings(init_timeout=30))
    except Exception as e:
        print("wandb ne répond pas, je continue sans :", e)
        return wandb.init(**options, mode="disabled")


def tracer_omega2(pred, vrai, dt):
    t = np.arange(len(vrai)) * dt
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(t, vrai[:, 1], color="#0050d8", linewidth=4, label="vrai")
    ax.plot(t, pred[:, 1], color="#e0101a", linewidth=1.5, label="prédit")
    ax.set_ylim(-1.6, 1.6)
    ax.set_xlabel("temps (s)")
    ax.set_ylabel(r"$\omega_2$ (rad/s)")
    ax.legend(loc="upper right", ncols=2, frameon=False)
    fig.tight_layout()
    return fig


def entrainer(cfg):
    sortie = cfg["sortie"]
    if os.path.exists(f"{sortie}/infos.json"):
        print(sortie, "est déjà fini, je ne le refais pas")
        return
    os.makedirs(sortie, exist_ok=True)
    with open(f"{sortie}/config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    torch.manual_seed(cfg["seed"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    x, I, x_val, I_val, dt = charger_donnees(cfg)
    n_pas_val = x_val.shape[1] - 1
    # 30 trajectoires fixes : 21 de la famille 0 et 9 de l'autre, comme dans les données
    choix = list(range(21)) + list(range(-9, 0))
    x_suivi, I_suivi = x_val[choix], I_val[choix]

    modele = creer_modele(cfg, I)
    n_params = sum(p.numel() for p in modele.parameters())
    print(sortie, ":", n_params, "paramètres")
    persistance = calculer_perte(x_val[:, :-1], x_val[:, 1:], dt).item()
    print(f"perte à un pas de la persistance : {persistance:.3g}")

    optimiseur = torch.optim.Adam(modele.parameters(), lr=cfg["lr"])
    decroissance = torch.optim.lr_scheduler.CosineAnnealingLR(optimiseur, cfg["n_iter"])
    run = ouvrir_wandb(cfg)
    tb = SummaryWriter(sortie)
    fichier = open(f"{sortie}/courbes.csv", "w", newline="")
    courbes = csv.DictWriter(fichier, ["iteration", "perte", "lr", "temps_valide"])
    courbes.writeheader()

    meilleur = -1
    debut = time.time()
    for it in range(1, cfg["n_iter"] + 1):
        K = cfg["K"]
        # je commence par des rollouts courts, plus faciles à apprendre
        if K == 20 and cfg.get("progressif", 1) and it <= cfg["n_iter"] / 3:
            K = 10
        x0, cibles, inerties = tirer_batch(x, I, cfg["batch"], K, generator)
        pred = modele.rollout(x0, inerties, K, dt)[:, 1:]
        perte = calculer_perte(pred, cibles, dt)
        optimiseur.zero_grad()
        perte.backward()
        torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        optimiseur.step()

        valeurs = {}
        if it % 100 == 0:
            valeurs = {"perte": perte.item(), "lr": decroissance.get_last_lr()[0]}
        if it % 500 == 0 or it == cfg["n_iter"]:
            with torch.no_grad():
                pred = modele.rollout(x_suivi[:, 0], I_suivi, n_pas_val, dt)
            valeurs["temps_valide"] = temps_valide(pred, x_suivi, dt).mean().item()
            print(f"{it} / {cfg['n_iter']} : perte {perte.item():.3g}, "
                  f"temps valide {valeurs['temps_valide']:.1f} s", flush=True)
            if valeurs["temps_valide"] > meilleur:
                meilleur = valeurs["temps_valide"]
                torch.save(modele.state_dict(), f"{sortie}/best.pt")
        if valeurs:
            courbes.writerow({"iteration": it, **valeurs})
            fichier.flush()
            run.log(valeurs, step=it)
            for nom, v in valeurs.items():
                tb.add_scalar(nom, v, it)
        decroissance.step()
    duree = time.time() - debut
    fichier.close()

    modele.load_state_dict(torch.load(f"{sortie}/best.pt"))
    with torch.no_grad():
        un_pas = calculer_perte(modele(x_val[:, :-1], I_val[:, None].expand(-1, n_pas_val, -1), dt),
                                x_val[:, 1:], dt).item()
        pred = modele.rollout(x_val[:1, 0], I_val[:1], n_pas_val, dt)
    print(f"perte à un pas sur la validation : {un_pas:.3g} (persistance : {persistance:.3g})")

    fig = tracer_omega2(pred[0], x_val[0], dt)
    fig.savefig(f"{sortie}/omega2.png", dpi=150)
    run.log({"omega_2": wandb.Image(fig)})
    tb.add_figure("omega_2", fig, cfg["n_iter"])
    tb.close()
    run.finish()

    infos = {"n_params": n_params, "duree_s": duree, "temps_valide_val": meilleur,
             "perte_un_pas_val": un_pas, "perte_un_pas_persistance": persistance}
    with open(f"{sortie}/infos.json", "w") as f:
        json.dump(infos, f, indent=2)


if __name__ == "__main__":
    # un seul cœur par entraînement, parce que j'en lance plusieurs en parallèle
    torch.set_num_threads(1)
    entrainer(lire_config())
