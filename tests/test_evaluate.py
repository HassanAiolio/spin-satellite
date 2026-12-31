import csv
import sys

import numpy as np
import pytest
import torch
import yaml

from scripts.make_data import generer
from scripts.regression import ajuster, produits
from src import evaluate, train
from src.models.mlp import MLP
from src.physics import euler_rhs, simuler

I = np.array([[1.0, 2.0, 3.0]])
W0 = np.array([[0.1, 1.0, 0.1]])
DT = 0.05


def test_vraie_dynamique():
    vrai = simuler(W0, I, 2000, DT)
    mesures, erreur, _ = evaluate.evaluer(simuler(W0, I, 2000, DT), vrai, I, DT)
    assert np.all(erreur == 0)
    assert mesures["temps_valide"][0] == pytest.approx(100)
    assert mesures["derive_E"][0] < 1e-7
    assert mesures["derive_L"][0] < 1e-7
    assert mesures["retournements_pred"][0] == 9


def test_persistance():
    vrai = simuler(W0, I, 2000, DT)
    pred = np.repeat(vrai[:, :1], 2001, axis=1)
    mesures, _, _ = evaluate.evaluer(pred, vrai, I, DT)
    # à la main : omega_1 change d'environ 0.1 rad/s par seconde, donc 10 % vers 1 s
    assert 0.5 < mesures["temps_valide"][0] < 1.5
    assert mesures["retournements_pred"][0] == 0
    assert mesures["retournements_vrai"][0] == 9
    # rien ne bouge, donc l'énergie est parfaite alors que la prédiction est mauvaise
    assert mesures["derive_E"][0] == 0


def test_modele_qui_explose():
    vrai = simuler(W0, I, 2000, DT)
    pred = vrai.copy()
    pred[:, 400:] = np.nan
    mesures, _, _ = evaluate.evaluer(pred, vrai, I, DT)
    assert mesures["temps_valide"][0] == pytest.approx(20)
    assert mesures["erreur_10s"][0] == 0
    assert mesures["erreur_50s"][0] == np.inf
    assert mesures["derive_E"][0] == np.inf


def test_hysteresis():
    # le passage par -0.2 ne compte pas, la descente à -1 compte une fois
    assert evaluate.compter_retournements(np.array([1, 0.3, -0.2, 0.3, 1, 0.1, -0.1, -1])) == 1


def test_meme_temps_valide_que_train():
    rng = np.random.default_rng(0)
    vrai = np.ones((50, 101, 3))
    pred = vrai + np.cumsum(rng.normal(size=vrai.shape), axis=1) * 0.01
    ici = evaluate.temps_valide(evaluate.erreur_relative(pred, vrai), DT)
    dans_train = train.temps_valide(torch.tensor(pred), torch.tensor(vrai), DT)
    assert np.allclose(ici, dans_train.numpy())


def test_script_complet(tmp_path, monkeypatch):
    # un faux run avec un MLP qui n'a rien appris, pour tester la lecture et l'écriture
    d = generer(0, 20, 2000, DT)
    np.savez(tmp_path / "mini.npz", **d)
    run = tmp_path / "run"
    run.mkdir()
    (tmp_path / "pas_fini").mkdir()
    (tmp_path / "resultats").mkdir()
    cfg = dict(modele="mlp", seed=0, sigma=0.0, K=1, n_train=14, largeur=8, cond_I=False,
               donnees=str(tmp_path / "mini.npz"))
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    (run / "infos.json").write_text('{"n_params": 131, "duree_s": 1.0}')
    torch.manual_seed(0)
    torch.save(MLP(8, False).state_dict(), run / "best.pt")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["evaluate", "run", "pas_fini", "--experience", "essai"])
    evaluate.main()

    with open("resultats/essai.csv", encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    assert [int(ligne["trajectoire"]) for ligne in lignes] == list(d["test"])
    for ligne in lignes:
        assert (ligne["distance"] == "") == (ligne["famille"] == "1")
    courbes = np.load("resultats/essai.npz")
    assert list(courbes["runs"]) == ["run"]
    assert courbes["erreur_mediane"].shape == (1, 2001)
    assert courbes["temps"][-1] == pytest.approx(100)


def test_regression_retrouve_euler():
    d = generer(0, 40, 400, DT)
    coefs = ajuster(d["omega"], d["inerties"], DT, 2, 0)
    # 1 + 3 + 6 produits de vitesses, pour chacune des 3 composantes
    assert coefs.shape == (10, 3)
    w = np.random.default_rng(0).normal(size=(50, 3))
    assert np.allclose(produits(w, I, 2, 0) @ coefs, euler_rhs(w, I), atol=0.01)
