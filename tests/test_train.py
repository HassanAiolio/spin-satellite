import json

import numpy as np
import torch
import yaml

from scripts.make_data import generer
from src.data import tirer_batch
from src.models.mlp import MLP
from src.train import calculer_perte, entrainer, temps_valide

DT = 0.05


def test_mlp():
    modele = MLP(128, cond_I=False)
    assert sum(p.numel() for p in modele.parameters()) == 17411
    x0 = torch.randn(4, 3)
    I = torch.tensor([[1.0, 2.0, 3.0]]).repeat(4, 1)
    for cond_I in [False, True]:
        traj = MLP(128, cond_I).rollout(x0, I, 10, DT)
        assert traj.shape == (4, 11, 3)
        assert torch.equal(traj[:, 0], x0)


def test_profondeur_et_activation():
    def n_params(modele):
        return sum(p.numel() for p in modele.parameters())

    # une couche cachée de plus ajoute 128 * 128 poids et 128 biais
    assert n_params(MLP(128, False, profondeur=3)) == 17411 + 128 * 129
    # l'activation n'a pas de paramètres
    assert n_params(MLP(128, False, activation="softplus")) == 17411


def test_temps_valide():
    vrai = torch.ones(4, 101, 3)
    pred = vrai.clone()
    pred[1, 40:] = 1.2
    pred[2, 60:] = torch.nan
    pred[3, 80:] = torch.inf
    # la première prédiction est parfaite, elle garde tout l'horizon
    attendu = torch.tensor([5.0, 2.0, 3.0, 4.0])
    assert torch.allclose(temps_valide(pred, vrai, DT), attendu)


def test_surapprendre_un_batch():
    torch.manual_seed(0)
    d = generer(0, 20, 100, DT)
    x = torch.tensor(d["omega"], dtype=torch.float32)
    I = torch.tensor(d["inerties"], dtype=torch.float32)
    x0, cibles, inerties = tirer_batch(x, I, 32, 1, torch.Generator().manual_seed(0))
    modele = MLP(128, cond_I=False)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=3e-3)
    pertes = []
    for _ in range(500):
        perte = calculer_perte(modele.rollout(x0, inerties, 1, DT)[:, 1:], cibles, DT)
        optimiseur.zero_grad()
        perte.backward()
        optimiseur.step()
        pertes.append(perte.item())
    assert pertes[-1] < pertes[0] / 1000


def test_entrainement_complet(tmp_path, monkeypatch):
    # je teste toute la boucle en 6 itérations, sans rien envoyer à wandb
    monkeypatch.setenv("WANDB_MODE", "disabled")
    np.savez(tmp_path / "mini.npz", **generer(0, 200, 40, DT))
    for modele in ["mlp", "node", "hnn"]:
        with open(f"configs/{modele}.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        run = tmp_path / modele
        cfg.update(donnees=str(tmp_path / "mini.npz"), sortie=str(run),
                   seed=0, groupe="essai", n_iter=6, K=20)
        entrainer(cfg)
        for nom in ["best.pt", "config.yaml", "courbes.csv", "omega2.png"]:
            assert (run / nom).exists()
        # les trois modèles ont presque la même taille, sinon la comparaison ne serait pas juste
        assert 17000 < json.loads((run / "infos.json").read_text())["n_params"] <= 17411
