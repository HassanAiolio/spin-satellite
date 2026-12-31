import torch
from torchdiffeq import odeint

from src.models.mlp import MLP


class NeuralODE(MLP):
    # même réseau que le MLP, je change seulement la façon d'avancer dans le temps

    def rollout(self, x0, I, n_pas, dt):
        def f(t, x):
            return self.pente(x, I)

        # sans autre option, rk4 fait un pas entre deux instants de t, donc un pas de dt
        t = torch.arange(n_pas + 1, dtype=x0.dtype) * dt
        # odeint met le temps en premier, je remets le batch devant
        return odeint(f, x0, t, method="rk4").movedim(0, 1)

    def forward(self, x, I, dt):
        return self.rollout(x, I, 1, dt)[:, 1]
