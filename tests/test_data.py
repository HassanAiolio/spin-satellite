import numpy as np
import torch

from scripts.make_data import generer, generer_inerties
from src.data import ajouter_bruit, dans_zone, decouper, tirer_batch


def test_decoupage():
    train, val, test = decouper(np.random.default_rng(0), 1000)
    assert (len(train), len(val), len(test)) == (700, 150, 150)
    # 1000 indices au total et 1000 valeurs différentes : aucun n'est partagé
    assert set(train) | set(val) | set(test) == set(range(1000))


def test_meme_seed():
    a = generer(0, 20, 50, 0.05)
    b = generer(0, 20, 50, 0.05)
    c = generer(1, 20, 50, 0.05)
    for cle in a:
        assert np.array_equal(a[cle], b[cle])
    assert not np.array_equal(a["omega"], c["omega"])


def test_batch():
    N, n_temps, K = 5, 30, 4
    # je mets le numéro de trajectoire et l'instant dans x, pour savoir ce qui a été tiré
    x = np.zeros((N, n_temps, 3))
    x[:, :, 0] = np.arange(N)[:, None]
    x[:, :, 1] = np.arange(n_temps)
    x = torch.tensor(ajouter_bruit(x, 0.0, 0), dtype=torch.float32)
    I = torch.arange(N, dtype=torch.float32)[:, None].repeat(1, 3)

    x0, cibles, inerties = tirer_batch(x, I, 1000, K, torch.Generator().manual_seed(0))
    assert x0.shape == (1000, 3) and cibles.shape == (1000, K, 3) and inerties.shape == (1000, 3)
    assert torch.equal(cibles[:, 0, 0], x0[:, 0])
    for k in range(K):
        assert torch.equal(cibles[:, k, 1], x0[:, 1] + k + 1)
    assert torch.equal(inerties[:, 0], x0[:, 0])
    assert cibles[:, :, 1].max() == n_temps - 1


def test_bruit():
    x = np.zeros((10, 1000, 3))
    a = ajouter_bruit(x, 0.05, seed=0)
    assert np.array_equal(a, ajouter_bruit(x, 0.05, seed=0))
    assert abs(a.std() - 0.05) < 0.002


def test_zones_inerties():
    d = generer_inerties(0, (70, 20, 20), 5, 0.05)
    I, zone = d["inerties"], d["zone"]
    assert np.all(I[:, 0] + I[:, 1] >= 1) and np.all(np.diff(I, axis=1) > 0)
    assert len(np.unique(I, axis=0)) == len(I)
    # l'entraînement ne doit rien voir du trou ni de l'extrapolation
    for i in np.concatenate([d["train"], d["val"]]):
        assert dans_zone(I[i, 0], I[i, 1], "entrainement")
        assert not dans_zone(I[i, 0], I[i, 1], "interpolation")
        assert not dans_zone(I[i, 0], I[i, 1], "extrapolation")
    noms, nombres = np.unique(zone[d["test"]], return_counts=True)
    assert list(noms) == ["entrainement", "extrapolation", "interpolation"] and set(nombres) == {20}
    assert set(d["train"]) | set(d["val"]) | set(d["test"]) == set(range(len(I)))
