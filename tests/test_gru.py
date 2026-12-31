import json
from functools import partial

import numpy as np
import torch

from scripts.comparer_observer import calage, derouler, derouler_mlp, regression
from scripts.make_data import generer_inerties
from src.models.gru import Observateur
from src.physics import simuler
from src.train_obs import couper, entrainer, tirer_ailleurs, tirer_fenetres

DT = 0.05


def test_formes():
    mesures = torch.randn(4, 400, 3)
    assert Observateur(32).rollout(mesures, 10, DT).shape == (4, 11, 3)


def test_fenetres():
    # x vaut l'indice du temps, je peux donc lire les instants tirés
    x = torch.arange(50.0)[None, :, None].expand(3, 50, 3)
    mesures, vrai, _ = tirer_fenetres(x, 200, 20, 10, torch.Generator().manual_seed(0))
    assert mesures.shape == (200, 20, 3) and vrai.shape == (200, 11, 3)
    # la cible commence au dernier instant observé, puis avance d'un pas à la fois
    assert torch.equal(mesures[:, -1], vrai[:, 0])
    assert torch.equal(vrai[:, 1:] - vrai[:, :-1], torch.ones(200, 10, 3))
    # le tout dernier instant de la trajectoire peut sortir
    assert vrai.max() == 49


def test_ailleurs():
    # x vaut le numéro du satellite, chaque morceau doit rester sur le bon
    x = torch.arange(3.0)[:, None, None].expand(3, 50, 3)
    i = torch.tensor([2, 0])
    w = tirer_ailleurs(x, i, 4, 5, torch.Generator().manual_seed(0))
    assert w.shape == (8, 6, 3)
    assert torch.equal(w[:, 0, 0], i.repeat_interleave(4).float())


def test_methodes_classiques():
    I = np.array([[0.4, 0.7, 1.0], [0.45, 0.8, 1.0]])
    w0 = np.array([[0.1, 1.0, 0.1], [0.5, 0.3, 0.8]])
    vrais = np.stack([(I[:, 1] - I[:, 2]) / I[:, 0], (I[:, 2] - I[:, 0]) / I[:, 1],
                      (I[:, 0] - I[:, 1]) / I[:, 2]], axis=1)
    omega = simuler(w0, I, 600, DT)
    mesures, _ = couper(omega, 400, 0.0)
    a = regression(mesures, DT)
    assert np.abs(a - vrais).max() < 1e-2
    x0, a = calage(mesures, a, DT)
    assert np.abs(a - vrais).max() < 1e-6
    assert np.abs(derouler(x0, a, 600, DT) - omega).max() < 1e-4


def test_ajuster_la_fiche():
    # les mesures viennent du MLP lui-même : en partant d'une fiche fausse, je dois mieux coller aux mesures
    torch.manual_seed(0)
    modele = Observateur(16).double()
    x0, vraie = torch.randn(2, 4, 3, dtype=torch.float64).numpy()
    with torch.no_grad():
        mesures = derouler_mlp(modele, x0, vraie, 399, DT)
        depart, fiche = calage(mesures, vraie + 0.2, DT, partial(derouler_mlp, modele))
        apres = derouler_mlp(modele, depart, fiche, 399, DT)
        avant = derouler_mlp(modele, x0, vraie + 0.2, 399, DT)
    assert np.abs(apres - mesures).max() < 1e-2 * np.abs(avant - mesures).max()


def test_entrainement_court(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    np.savez(tmp_path / "d.npz", **generer_inerties(0, (10, 4, 2), 600, DT))
    sortie = tmp_path / "run"
    entrainer({"modele": "gru", "donnees": str(tmp_path / "d.npz"), "largeur": 16, "n_obs": 400,
               "K": 10, "departs": 4, "lr": 0.001, "batch": 8, "n_iter": 20, "sigma": 0.05, "n_train": 10,
               "seed": 0, "groupe": "test", "sortie": str(sortie)})
    assert (sortie / "best.pt").exists()
    assert "duree_s" in json.loads((sortie / "infos.json").read_text())
