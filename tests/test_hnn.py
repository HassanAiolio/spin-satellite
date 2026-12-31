import numpy as np
import torch

from scripts.make_data import generer
from src.data import tirer_batch
from src.models.hnn import HNN, HNNDissipatif, champ_lie_poisson
from src.models.node import NeuralODE
from src.physics import euler_rhs, norme_L, rhs_dissipation
from src.train import calculer_perte

DT = 0.05


def derive_L(modele):
    # je compare |L| au départ et après 1000 pas, sans aucun entraînement
    torch.manual_seed(0)
    x0 = torch.randn(20, 3, dtype=torch.float64)
    I = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64).repeat(20, 1)
    with torch.no_grad():
        traj = modele.double().rollout(x0, I, 1000, DT)
    assert not traj.requires_grad
    L = norme_L(traj.numpy(), I[:, None].numpy())
    return np.max(np.abs(L / L[:, :1] - 1))


def test_le_vrai_H_redonne_euler():
    # à la main, première composante : L2 * w3 - L3 * w2 = (I2 - I3) * w2 * w3
    rng = np.random.default_rng(0)
    w = rng.normal(size=(100, 3))
    I = np.sort(rng.uniform(1, 3, size=(100, 3)), axis=1)
    I_t = torch.tensor(I)
    dL = champ_lie_poisson(lambda L: 0.5 * (L**2 / I_t).sum(dim=-1), torch.tensor(I * w))
    assert np.allclose(dL.detach().numpy() / I, euler_rhs(w, I), atol=1e-12)


def test_norme_L_conservee_sans_entrainement():
    torch.manual_seed(0)
    assert derive_L(HNN(128, cond_I=False)) < 1e-6
    # la Neural ODE n'a rien qui l'oblige à conserver |L|
    assert derive_L(NeuralODE(128, cond_I=False)) > 0.01


def test_dissipatif_contient_la_vraie_dynamique():
    # je remplace le réseau par la vraie énergie et par une sortie constante s
    rng = np.random.default_rng(0)
    w = torch.tensor(rng.normal(size=(100, 3)))
    I = torch.tensor(np.sort(rng.uniform(1, 3, size=(100, 3)), axis=1))
    s = torch.tensor(-2.0, dtype=torch.float64)
    modele = HNNDissipatif(16, cond_I=False)
    modele.reseau = lambda L, I: torch.stack([0.5 * (L**2 / I).sum(dim=-1), s.expand(len(L))], dim=-1)
    c = 0.01 * np.log(1 + np.exp(-2.0))
    assert np.allclose(modele.pente(w, I).detach().numpy(), rhs_dissipation(w.numpy(), I.numpy(), c), atol=1e-12)


def test_dissipatif_sans_entrainement():
    torch.manual_seed(0)
    modele = HNNDissipatif(128, cond_I=False)
    # |L| reste constant, et l'énergie apprise baisse
    assert derive_L(modele) < 1e-6
    x0 = torch.randn(20, 3, dtype=torch.float64)
    I = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64).repeat(20, 1)
    with torch.no_grad():
        traj = modele.rollout(x0, I, 200, DT)
        H = modele.reseau(I[:, None] * traj, I[:, None].expand(-1, 201, -1))[..., 0]
    assert (H.diff(dim=1) < 1e-9).all()
    assert (H[:, -1] < H[:, 0]).all()


def test_interface():
    x0 = torch.randn(4, 3)
    I = torch.tensor([[1.0, 2.0, 3.0]]).repeat(4, 1)
    for classe, cond_I in [(HNN, False), (HNN, True), (HNNDissipatif, False), (HNNDissipatif, True)]:
        modele = classe(128, cond_I)
        traj = modele.rollout(x0, I, 10, DT)
        assert traj.shape == (4, 11, 3)
        assert torch.equal(traj[:, 0], x0)
        assert torch.allclose(modele(x0, I, DT), traj[:, 1])


def test_surapprendre_un_batch():
    torch.manual_seed(0)
    d = generer(0, 20, 100, DT)
    x = torch.tensor(d["omega"], dtype=torch.float32)
    I = torch.tensor(d["inerties"], dtype=torch.float32)
    x0, cibles, inerties = tirer_batch(x, I, 32, 5, torch.Generator().manual_seed(0))
    modele = HNN(128, cond_I=False)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=3e-3)
    pertes = []
    for _ in range(300):
        perte = calculer_perte(modele.rollout(x0, inerties, 5, DT)[:, 1:], cibles, DT)
        optimiseur.zero_grad()
        perte.backward()
        optimiseur.step()
        pertes.append(perte.item())
    assert pertes[-1] < pertes[0] / 1000
