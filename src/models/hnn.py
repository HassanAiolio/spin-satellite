import torch
from torch import nn

from src.models.node import NeuralODE


def champ_lie_poisson(H, L):
    # dL/dt = L x grad H, valable pour n'importe quelle fonction H
    entrainement = torch.is_grad_enabled()
    # le modèle a besoin du gradient de H même pendant l'évaluation
    with torch.enable_grad():
        if not L.requires_grad:
            L = L.detach().requires_grad_()
        # create_graph pour que la perte puisse ensuite dériver ce gradient par rapport aux poids
        dH = torch.autograd.grad(H(L).sum(), L, create_graph=entrainement)[0]
    return torch.linalg.cross(L, dH)


class HNN(NeuralODE):
    # même intégration que la Neural ODE, mais la pente vient d'une énergie apprise

    def __init__(self, largeur, cond_I, profondeur=2, activation="tanh"):
        super().__init__(largeur, cond_I, profondeur, activation)
        # une seule sortie : l'énergie H
        self.g[-1] = nn.Linear(largeur, 1)

    def pente(self, x, I):
        # j'apprends en L = I * omega, puis je reviens en omega
        dL = champ_lie_poisson(lambda L: self.reseau(L, I), I * x)
        return dL / I


class HNNDissipatif(HNN):
    # le réseau sort aussi un freinage d, pour un satellite qui perd de l'énergie

    def __init__(self, largeur, cond_I, profondeur=2, activation="tanh"):
        super().__init__(largeur, cond_I, profondeur, activation)
        self.g[-1] = nn.Linear(largeur, 2)

    def pente(self, x, I):
        L = I * x
        dL = champ_lie_poisson(lambda L: self.reseau(L, I)[..., 0], L)
        # d est positif, donc H peut seulement baisser ; 0.01 pour partir d'un petit freinage
        d = 0.01 * nn.functional.softplus(self.reseau(L, I)[..., 1:])
        # ce terme est perpendiculaire à L, donc |L| reste constant
        return (dL + d * torch.linalg.cross(L, dL)) / I
