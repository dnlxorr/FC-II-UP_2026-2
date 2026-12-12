# -*- coding: utf-8 -*-
"""Fase 2.1: oscilaciones de Rabi en el vacio (wr = wq)."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from comun import *


def main():
    wr = WQ
    psi0 = np.kron(ket_e, fock(0))
    H = H_JC(wr, marco=wr)
    t, psi = evolucion_schrodinger(H, psi0, 50.0, 0.01)

    Pe = esperado(psi, PE).real
    n = esperado(psi, NUM).real
    norma = np.sum(np.abs(psi) ** 2, axis=1)

    # Frecuencia: instantes en que Pe - 1/2 cambia de signo (separados medio periodo)
    s = Pe - 0.5
    i = np.where(s[:-1] * s[1:] < 0)[0]
    ceros = t[i] - s[i] * (t[i + 1] - t[i]) / (s[i + 1] - s[i])
    periodo = 2 * np.mean(np.diff(ceros))

    # Comprobacion en el marco de laboratorio con un integrador adaptativo
    H_lab = H_JC(wr)
    sol = solve_ivp(lambda _, y: -1j * (H_lab @ y), (0, 50), psi0, method="DOP853",
                    t_eval=t[::100], rtol=1e-10, atol=1e-12)
    Pe_lab = esperado(sol.y.T, PE).real

    print(f"Periodo medido          : {periodo:.6f} ns")
    print(f"Frecuencia medida       : {1 / periodo:.6f} GHz   (2g/2pi = {2 * G / DOS_PI:.6f} GHz)")
    print(f"max |Pe - cos^2(gt)|    : {np.max(np.abs(Pe - np.cos(G * t) ** 2)):.2e}")
    print(f"max |Pe + <n> - 1|      : {np.max(np.abs(Pe + n - 1)):.2e}")
    print(f"max |norma - 1|         : {np.max(np.abs(norma - 1)):.2e}")
    print(f"max |RK4 - DOP853 (lab)|: {np.max(np.abs(Pe[::100] - Pe_lab)):.2e}")

    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(t, Pe, label=r"$P_e(t)$")
    ax.plot(t, n, label=r"$\langle\hat n(t)\rangle$")
    ax.plot(t[::80], np.cos(G * t[::80]) ** 2, "k.", ms=4, label=r"$\cos^2(gt)$")
    ax.set_xlabel("t (ns)")
    ax.legend(loc="upper right")
    guardar(fig, "fig4_rabi.png")


if __name__ == "__main__":
    main()
