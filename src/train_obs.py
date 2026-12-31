import csv
import json
import os
import time

import numpy as np
import torch
import wandb
import yaml
from torch.utils.tensorboard import SummaryWriter

from src.data import ajouter_bruit
from src.models.gru import Observateur
from src.train import calculer_perte, lire_config, ouvrir_wandb, temps_valide, tracer_omega2

# le bruit des satellites de validation est toujours le même, pour comparer les méthodes
SEED_BRUIT = 100


def tirer_fenetres(x, B, n_obs, K, generator):
    N, n_temps = x.shape[:2]
    i = torch.randint(N, (B,), generator=generator)
    t = torch.randint(n_temps - n_obs - K + 1, (B,), generator=generator)
    w = x[i[:, None], t[:, None] + torch.arange(n_obs + K)]
    # le dernier instant observé est aussi le point de départ de la prédiction
    return w[:, :n_obs], w[:, n_obs - 1:], i


def tirer_ailleurs(x, i, M, K, generator):
    # M petits morceaux pris n'importe où dans la trajectoire des mêmes satellites
    t = torch.randint(x.shape[1] - K, (len(i), M), generator=generator)
    return x[i[:, None, None], t[:, :, None] + torch.arange(K + 1)].flatten(0, 1)


def calculer_perte_obs(modele, x, cfg, dt, generator):
    # M = 0 correspond à mon premier essai, qui prédisait seulement la suite directe
    M, K, sigma = cfg.get("departs", 0), cfg["K"], cfg["sigma"]
    propres, vrai, i = tirer_fenetres(x, cfg["batch"], cfg["n_obs"], K, generator)
    # un bruit neuf à chaque fois : je m'entraîne en simulation, il est gratuit
    mesures = propres + sigma * torch.randn(propres.shape, generator=generator)
    if M == 0:
        return ((modele.rollout(mesures, K, dt) - vrai) ** 2).mean()
    x0, fiche = modele.lire(mesures)
    # la fiche doit servir partout, elle est donc obligée de décrire le satellite
    w = tirer_ailleurs(x, i, M, K, generator)
    pred = modele.mlp.rollout(w[:, 0], fiche.repeat_interleave(M, dim=0), K, dt)
    # 1 veut dire que le départ corrigé ne vaut pas mieux que la mesure brute
    perte_depart = ((x0 - vrai[:, 0]) ** 2).mean() / sigma**2
    # avec 0.01, les deux pertes ont à peu près la même taille
    return calculer_perte(pred[:, 1:], w[:, 1:], dt) + 0.01 * perte_depart


def couper(omega, n_obs, sigma):
    # j'observe le début de la trajectoire avec du bruit, la vraie suite sert de cible
    mesures = ajouter_bruit(omega[:, :n_obs], sigma, SEED_BRUIT)
    return mesures, omega[:, n_obs - 1:]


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
    d = np.load(cfg["donnees"])
    omega, dt = d["omega"], float(d["dt"])
    x = torch.tensor(omega[d["train"][:cfg["n_train"]]], dtype=torch.float32)
    mesures_val, vrai_val = [torch.tensor(a, dtype=torch.float32)
                             for a in couper(omega[d["val"]], cfg["n_obs"], cfg["sigma"])]

    modele = Observateur(cfg["largeur"])
    if cfg.get("departs", 0) > 0:
        # au début la correction vaut 0, le GRU part donc de la mesure brute
        torch.nn.init.zeros_(modele.correction.weight)
        torch.nn.init.zeros_(modele.correction.bias)
    n_params = sum(p.numel() for p in modele.parameters())
    print(sortie, ":", n_params, "paramètres")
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
        perte = calculer_perte_obs(modele, x, cfg, dt, generator)
        optimiseur.zero_grad()
        perte.backward()
        torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        optimiseur.step()

        valeurs = {}
        if it % 100 == 0:
            valeurs = {"perte": perte.item(), "lr": decroissance.get_last_lr()[0]}
        if it % 500 == 0 or it == cfg["n_iter"]:
            with torch.no_grad():
                pred = modele.rollout(mesures_val, vrai_val.shape[1] - 1, dt)
            valeurs["temps_valide"] = temps_valide(pred, vrai_val, dt).mean().item()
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
        pred = modele.rollout(mesures_val[:1], vrai_val.shape[1] - 1, dt)
    fig = tracer_omega2(pred[0], vrai_val[0], dt)
    fig.savefig(f"{sortie}/omega2.png", dpi=150)
    run.log({"omega_2": wandb.Image(fig)})
    tb.add_figure("omega_2", fig, cfg["n_iter"])
    tb.close()
    run.finish()

    with open(f"{sortie}/infos.json", "w") as f:
        json.dump({"n_params": n_params, "duree_s": duree, "temps_valide_val": meilleur}, f, indent=2)


if __name__ == "__main__":
    torch.set_num_threads(1)
    entrainer(lire_config())
