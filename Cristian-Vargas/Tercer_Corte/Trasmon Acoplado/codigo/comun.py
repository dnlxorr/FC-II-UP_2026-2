# -*- coding: utf-8 -*-
"""Funciones compartidas por los scripts del taller (transmon + cavidad).

Unidades: tiempo en ns, frecuencias angulares en rad/ns, hbar = 1.
Base del espacio conjunto:  |g,0..Nmax>, |e,0..Nmax>   (qubit (x) cavidad).
"""
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

CARPETA_FIG = Path(__file__).resolve().parent / "figuras"
CARPETA_FIG.mkdir(exist_ok=True)

# ---------------- Parametros de la Fase 2 ----------------
DOS_PI = 2.0 * np.pi
WQ = DOS_PI * 5.0       # frecuencia del qubit
G = DOS_PI * 0.05       # acoplamiento
NMAX = 20               # maximo numero de fotones
DIM_C = NMAX + 1

# ---------------- Operadores ----------------
a = np.diag(np.sqrt(np.arange(1, DIM_C)), k=1)       # a|n> = sqrt(n)|n-1>
I_c = np.eye(DIM_C)
I_q = np.eye(2)
sm = np.array([[0, 1], [0, 0]])                      # sigma_- = |g><e|
sz = np.diag([-1, 1])                                # |g> -> -1, |e> -> +1

A = np.kron(I_q, a)
SM = np.kron(sm, I_c)
SZ = np.kron(sz, I_c)
NUM = A.conj().T @ A                                 # numero de fotones
PE = SM.conj().T @ SM                                # proyector en |e>
PG = SM @ SM.conj().T                                # proyector en |g>

ket_g = np.array([1, 0], dtype=complex)
ket_e = np.array([0, 1], dtype=complex)


def fock(n):
    v = np.zeros(DIM_C, dtype=complex)
    v[n] = 1.0
    return v


def coherente(alfa):
    """Estado coherente truncado en NMAX y renormalizado."""
    c = np.zeros(DIM_C, dtype=complex)
    c[0] = np.exp(-abs(alfa) ** 2 / 2)
    for n in range(1, DIM_C):
        c[n] = c[n - 1] * alfa / np.sqrt(n)          # recurrencia, sin factoriales
    return c / np.linalg.norm(c)


def H_JC(wr, wq=WQ, g=G, marco=0.0):
    """Hamiltoniano de Jaynes-Cummings.

    marco: frecuencia del marco rotante. Con marco = wr se resta
    wr*(a^+ a + sigma_z/2), que conmuta con H_JC.
    """
    interaccion = g * (A.conj().T @ SM + A @ SM.conj().T)
    return (wr - marco) * NUM + 0.5 * (wq - marco) * SZ + interaccion


def rk4(f, y0, t_final, dt):
    """Runge-Kutta de 4o orden con paso fijo. Devuelve tiempos y estados."""
    n_pasos = int(round(t_final / dt))
    t = np.linspace(0.0, t_final, n_pasos + 1)
    h = t[1] - t[0]
    y = np.empty((n_pasos + 1,) + y0.shape, dtype=complex)
    y[0] = y0
    for i in range(n_pasos):
        k1 = f(y[i])
        k2 = f(y[i] + 0.5 * h * k1)
        k3 = f(y[i] + 0.5 * h * k2)
        k4 = f(y[i] + h * k3)
        y[i + 1] = y[i] + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


def evolucion_schrodinger(H, psi0, t_final, dt):
    M = -1j * H
    return rk4(lambda psi: M @ psi, psi0, t_final, dt)


def evolucion_exacta(H, psi0, t):
    """Referencia: psi(t) = V exp(-iEt) V^+ psi0."""
    E, V = np.linalg.eigh(H)
    c = V.conj().T @ psi0
    return (np.exp(-1j * np.outer(t, E)) * c) @ V.T


def esperado(psi_t, O):
    """<psi(t)|O|psi(t)> para todos los tiempos."""
    return np.einsum("ti,ij,tj->t", psi_t.conj(), O, psi_t)


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(CARPETA_FIG / nombre, dpi=200)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)
