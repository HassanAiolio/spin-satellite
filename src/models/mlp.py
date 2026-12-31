import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, largeur, cond_I, profondeur=2, activation="tanh"):
        super().__init__()
        self.cond_I = cond_I
        activations = {"tanh": nn.Tanh, "softplus": nn.Softplus}
        couches = []
        n_entrees = 6 if cond_I else 3
        for _ in range(profondeur):
            couches += [nn.Linear(n_entrees, largeur), activations[activation]()]
            n_entrees = largeur
        self.g = nn.Sequential(*couches, nn.Linear(largeur, 3))
        # moyenne et écart-type des inerties d'entraînement, sauvés avec les poids
        self.register_buffer("I_moyenne", torch.zeros(3))
        self.register_buffer("I_ecart", torch.ones(3))

    def reseau(self, x, I):
        if self.cond_I:
            x = torch.cat([x, (I - self.I_moyenne) / self.I_ecart], dim=-1)
        return self.g(x)

    def pente(self, x, I):
        return self.reseau(x, I)

    def forward(self, x, I, dt):
        # le réseau prédit la pente, comme ça il n'a pas à réapprendre x lui-même
        return x + dt * self.pente(x, I)

    def rollout(self, x0, I, n_pas, dt):
        etats = [x0]
        for _ in range(n_pas):
            etats.append(self(etats[-1], I, dt))
        return torch.stack(etats, dim=1)
