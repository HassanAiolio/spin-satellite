import numpy as np
from scipy.integrate import solve_ivp

from src.physics import energie, euler_rhs, norme_L, rhs_dissipation, simuler

I = np.array([[1.0, 2.0, 3.0]])
W0 = np.array([[0.1, 1.0, 0.1]])
DT = 0.05


def test_conservation():
    traj = simuler(W0, I, 2000, DT)
    E = energie(traj, I)
    L = norme_L(traj, I)
    assert np.max(np.abs(E / E[:, :1] - 1)) < 1e-6
    assert np.max(np.abs(L / L[:, :1] - 1)) < 1e-6


def test_accord_scipy():
    traj = simuler(W0, I, 100, DT)
    t = np.arange(101) * DT
    # DOP853 est d'ordre 8 et adapte son pas, je m'en sers comme référence
    sol = solve_ivp(lambda t, w: euler_rhs(w, I[0]), (0, t[-1]), W0[0],
                    method="DOP853", t_eval=t, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(traj[0] - sol.y.T)) < 1e-6


def test_axes_stables():
    # je pars presque sur l'axe 1, puis presque sur l'axe 3
    w0 = np.array([[1.0, 0.01, 0.01], [0.01, 0.01, 1.0]])
    traj = simuler(w0, np.repeat(I, 2, axis=0), 2000, DT)
    # en linéarisant je trouve un écart de 0.02 au maximum, je prends 0.03
    assert np.max(np.abs(traj[0, :, 1:])) < 0.03
    assert np.max(np.abs(traj[1, :, :2])) < 0.03


def test_dissipation():
    c = 0.001
    traj = simuler(W0, I, 2000, DT, c)
    L = norme_L(traj, I)
    assert np.max(np.abs(L / L[:, :1] - 1)) < 1e-6
    assert np.all(np.diff(energie(traj, I)) < 0)
    # à la main : dE/dt = -c |L x omega|^2
    w = np.random.default_rng(0).normal(size=(50, 3))
    dE = np.sum(I * w * rhs_dissipation(w, I, c), axis=1)
    assert np.allclose(dE, -c * np.sum(np.cross(I * w, w) ** 2, axis=1))
