import torch
from torchdiffeq import odeint

from scripts.make_data import generer
from src.data import tirer_batch
from src.models.mlp import MLP
from src.models.node import NeuralODE
from src.train import calculer_perte

DT = 0.05


def donnees_torch(n_pas):
    d = generer(0, 20, n_pas, DT)
    return (torch.tensor(d["omega"], dtype=torch.float32),
            torch.tensor(d["inerties"], dtype=torch.float32))


def test_odeint_avec_la_vraie_physique():
    # sans réseau : je donne les équations d'Euler à odeint et je compare aux données
    x, I = donnees_torch(50)
    I1, I2, I3 = I.unbind(-1)

    def euler(t, w):
        w1, w2, w3 = w.unbind(-1)
        return torch.stack([(I2 - I3) / I1 * w2 * w3,
                            (I3 - I1) / I2 * w3 * w1,
                            (I1 - I2) / I3 * w1 * w2], dim=-1)

    traj = odeint(euler, x[:, 0], torch.arange(51) * DT, method="rk4").movedim(0, 1)
    assert (traj - x).abs().max() < 1e-5


def test_interface():
    x0 = torch.randn(4, 3)
    I = torch.tensor([[1.0, 2.0, 3.0]]).repeat(4, 1)
    for cond_I in [False, True]:
        modele = NeuralODE(128, cond_I)
        traj = modele.rollout(x0, I, 10, DT)
        assert traj.shape == (4, 11, 3)
        assert torch.equal(traj[:, 0], x0)
        assert torch.allclose(modele(x0, I, DT), traj[:, 1])


def test_le_mlp_est_un_schema_d_euler():
    # avec les mêmes poids et method="euler", odeint redonne notre MLP
    torch.manual_seed(0)
    mlp = MLP(128, cond_I=False)
    x0 = torch.randn(4, 3)
    traj = odeint(lambda t, x: mlp.pente(x, None), x0, torch.arange(11) * DT, method="euler")
    assert torch.allclose(traj.movedim(0, 1), mlp.rollout(x0, None, 10, DT), atol=1e-5)


def test_surapprendre_un_batch():
    torch.manual_seed(0)
    x, I = donnees_torch(100)
    x0, cibles, inerties = tirer_batch(x, I, 32, 5, torch.Generator().manual_seed(0))
    modele = NeuralODE(128, cond_I=False)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=3e-3)
    pertes = []
    for _ in range(300):
        perte = calculer_perte(modele.rollout(x0, inerties, 5, DT)[:, 1:], cibles, DT)
        optimiseur.zero_grad()
        perte.backward()
        optimiseur.step()
        pertes.append(perte.item())
    assert pertes[-1] < pertes[0] / 1000
