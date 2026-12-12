# -*- coding: utf-8 -*-
"""Fase 2.2: colapso y resurgimiento con la cavidad en estado coherente."""
import numpy as np
import matplotlib.pyplot as plt
from comun import *


def main():
    nbar = 4.0
    psi0 = np.kron(ket_e, coherente(np.sqrt(nbar)))
    H = H_JC(WQ, marco=WQ)
    t, psi = evolucion_schrodinger(H, psi0, 150.0, 0.01)
    Pe = esperado(psi, PE).real
    n = esperado(psi, NUM).real

    # Serie analitica con los mismos coeficientes truncados
    p = np.abs(coherente(np.sqrt(nbar))) ** 2
    m = np.arange(DIM_C)
    Om = 2 * G * np.sqrt(m + 1.0)
    Om[NMAX] = 0.0           # |e,Nmax> no tiene pareja dentro del espacio truncado
    Pe_serie = 0.5 + 0.5 * np.cos(np.outer(t, Om)) @ p

    t_col = np.sqrt(2 * (nbar + 1) / nbar) / G
    t_rev = 2 * np.pi * np.sqrt(nbar + 1) / G
    ventana = (t > 25) & (t < 70)
    print(f"Probabilidad de Poisson en n=Nmax : {p[-1]:.2e}")
    print(f"Tiempo de colapso (estimacion)    : {t_col:.2f} ns")
    print(f"Tiempo de resurgimiento (estim.)  : {t_rev:.2f} ns")
    desv = np.abs(Pe - 0.5)[ventana]
    print(f"Maximo de |Pe-0.5| en 25-70 ns    : {desv.max():.3f} en t={t[ventana][desv.argmax()]:.2f} ns")
    meseta = (t > 12) & (t < 25)
    print(f"Maximo de |Pe-0.5| en 12-25 ns    : {np.abs(Pe - 0.5)[meseta].max():.3f}")
    print(f"max |RK4 - serie analitica|       : {np.max(np.abs(Pe - Pe_serie)):.2e}")
    print(f"max |norma - 1|                   : {np.max(np.abs(np.sum(np.abs(psi)**2, axis=1) - 1)):.2e}")

    fig, ejes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    ejes[0].plot(t, Pe, lw=1)
    env = np.exp(-(G * t) ** 2 * nbar / (2 * (nbar + 1)))
    ejes[0].plot(t, 0.5 + 0.5 * env, "k--", lw=1, label="envolvente de colapso")
    ejes[0].axvline(t_rev, color="C3", ls=":", label=r"$t_r$ estimado")
    ejes[0].set_ylabel(r"$P_e(t)$")
    ejes[0].legend()
    ejes[1].plot(t, n, color="C1", lw=1)
    ejes[1].set_ylabel(r"$\langle\hat n\rangle$")
    ejes[1].set_xlabel("t (ns)")
    guardar(fig, "fig5_colapso.png")


if __name__ == "__main__":
    main()
