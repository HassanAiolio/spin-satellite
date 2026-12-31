import numpy as np
import torch

# bornes de I1 puis de I2, avec I3 = 1
ZONES = {
    "entrainement": [(0.35, 0.50), (0.65, 0.85)],
    "interpolation": [(0.41, 0.44), (0.73, 0.77)],
    "extrapolation": [(0.50, 0.65), (0.85, 0.95)],
}


def dans_zone(I1, I2, zone):
    (a1, b1), (a2, b2) = ZONES[zone]
    return a1 <= I1 <= b1 and a2 <= I2 <= b2


def tirer_inerties(rng, N, zone):
    (a1, b1), (a2, b2) = ZONES[zone]
    inerties = []
    while len(inerties) < N:
        I1, I2 = rng.uniform(a1, b1), rng.uniform(a2, b2)
        # un vrai solide vérifie toujours I1 + I2 >= I3
        if I1 + I2 < 1:
            continue
        # je laisse un trou dans l'entraînement, il sert à tester l'interpolation
        if zone == "entrainement" and dans_zone(I1, I2, "interpolation"):
            continue
        inerties.append([I1, I2, 1.0])
    return np.array(inerties)


def tirer_omega0(rng, N):
    n_flip = round(0.7 * N)
    n_sphere = N - n_flip

    # famille 0 : presque autour de l'axe 2, ce sont les satellites qui se retournent
    w_flip = np.ones((n_flip, 3))
    w_flip[:, 0] = rng.uniform(-0.2, 0.2, n_flip)
    w_flip[:, 2] = rng.uniform(-0.2, 0.2, n_flip)

    # famille 1 : une gaussienne normalisée donne une direction uniforme sur la sphère
    direction = rng.normal(size=(n_sphere, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    w_sphere = direction * rng.uniform(0.5, 1.5, (n_sphere, 1))

    w0 = np.concatenate([w_flip, w_sphere])
    famille = np.repeat([0, 1], [n_flip, n_sphere])
    ordre = rng.permutation(N)
    return w0[ordre], famille[ordre]


def decouper(rng, N):
    indices = rng.permutation(N)
    n_train = round(0.7 * N)
    n_val = round(0.15 * N)
    return indices[:n_train], indices[n_train:n_train + n_val], indices[n_train + n_val:]


def ajouter_bruit(x, sigma, seed):
    # à appeler une seule fois, sur l'entraînement seulement
    rng = np.random.default_rng(seed)
    return x + sigma * rng.normal(size=x.shape)


def tirer_batch(x, I, B, K, generator):
    N, n_temps = x.shape[:2]
    i = torch.randint(N, (B,), generator=generator)
    # je m'arrête à n_temps - K pour que les K cibles existent toujours
    t = torch.randint(n_temps - K, (B,), generator=generator)
    pas = torch.arange(1, K + 1)
    x0 = x[i, t]
    cibles = x[i[:, None], t[:, None] + pas]
    return x0, cibles, I[i]
