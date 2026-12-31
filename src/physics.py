import numpy as np


def euler_rhs(w, I):
    # avec [..., i], ça marche pour une trajectoire (3,) comme pour N trajectoires (N, 3)
    w1, w2, w3 = w[..., 0], w[..., 1], w[..., 2]
    I1, I2, I3 = I[..., 0], I[..., 1], I[..., 2]

    dw1 = (I2 - I3) / I1 * w2 * w3
    dw2 = (I3 - I1) / I2 * w3 * w1
    dw3 = (I1 - I2) / I3 * w1 * w2
    return np.stack([dw1, dw2, dw3], axis=-1)


def rhs_dissipation(w, I, c):
    # perte d'énergie interne : ce terme est perpendiculaire à L, donc |L| ne change pas
    L = I * w
    return euler_rhs(w, I) + c * np.cross(L, np.cross(L, w)) / I


def energie(w, I):
    return 0.5 * np.sum(I * w**2, axis=-1)


def norme_L(w, I):
    # L tourne dans le repère du corps, donc je ne garde que sa norme
    return np.linalg.norm(I * w, axis=-1)


def rk4_step(f, x, dt):
    k1 = f(x)
    k2 = f(x + dt / 2 * k1)
    k3 = f(x + dt / 2 * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def simuler(w0, I, n_pas, dt, c=0.0):
    def f(w):
        return rhs_dissipation(w, I, c)

    traj = np.zeros((len(w0), n_pas + 1, 3))
    traj[:, 0] = w0
    # je boucle seulement sur le temps, les N trajectoires avancent ensemble
    for k in range(n_pas):
        traj[:, k + 1] = rk4_step(f, traj[:, k], dt)
    return traj
