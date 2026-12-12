# -*- coding: utf-8 -*-
"""Fase 2.3: regimen dispersivo. Fase de la cavidad condicionada al qubit."""
import numpy as np
import matplotlib.pyplot as plt
from comun import *


def main():
    wr = DOS_PI * 6.0
    Delta = WQ - wr
    chi = G**2 / Delta
    alfa0 = 2.0
    psi0 = np.kron((ket_g + ket_e) / np.sqrt(2), coherente(alfa0))
    H = H_JC(wr, marco=wr)                      # marco rotante de la cavidad
    t, psi = evolucion_schrodinger(H, psi0, 200.0, 0.01)

    # Amplitud de la cavidad condicionada a cada estado del qubit
    a_g = esperado(psi, PG @ A) / esperado(psi, PG).real
    a_e = esperado(psi, PE @ A) / esperado(psi, PE).real
    f_g = np.unwrap(np.angle(a_g))
    f_e = np.unwrap(np.angle(a_e))
    pend_g = np.polyfit(t, f_g, 1)[0]
    pend_e = np.polyfit(t, f_e, 1)[0]

    # Coherencia del qubit rho_eg = sum_n c_{e,n} c*_{g,n}
    cg, ce = psi[:, :DIM_C], psi[:, DIM_C:]
    coh = np.abs(np.sum(ce * cg.conj(), axis=1))
    coh_teo = 0.5 * np.exp(-2 * alfa0**2 * np.sin(chi * t) ** 2)

    exacta = evolucion_exacta(H, psi0, t[::100])
    print(f"chi/2pi                 : {chi / DOS_PI * 1e3:.4f} MHz")
    print(f"n critico Delta^2/4g^2  : {Delta**2 / (4 * G**2):.1f}")
    print(f"pendiente fase |g>      : {pend_g:.6f} rad/ns  (teoria +chi = {chi:.6f})")
    print(f"pendiente fase |e>      : {pend_e:.6f} rad/ns  (teoria -chi = {-chi:.6f})")
    print(f"t con separacion pi     : {np.interp(np.pi, f_e - f_g, t):.2f} ns "
          f"(teoria {np.pi / (2 * abs(chi)):.2f} ns)")
    for tt in (0, 50, 100, 200):
        i = np.argmin(abs(t - tt))
        print(f"t={tt:3d}: fase_g={f_g[i]:+.3f} fase_e={f_e[i]:+.3f} |a_g|={abs(a_g[i]):.3f} "
              f"|a_e|={abs(a_e[i]):.3f} coh={coh[i]:.4f}")
    print(f"max |coh - teoria|      : {np.max(np.abs(coh - coh_teo)):.3e}")
    print(f"max |RK4 - exacta|      : {np.max(np.abs(psi[::100] - exacta)):.2e}")

    fig, ejes = plt.subplots(2, 1, figsize=(9, 5.8), sharex=True)
    ejes[0].plot(t, f_g, label=r"cavidad | $g$")
    ejes[0].plot(t, f_e, label=r"cavidad | $e$")
    ejes[0].plot(t, chi * t, "k--", lw=1, label=r"$\pm\chi t$")
    ejes[0].plot(t, -chi * t, "k--", lw=1)
    ejes[0].set_ylabel("fase (rad)")
    ejes[0].legend()
    ejes[1].plot(t, coh, label=r"$|\rho_{eg}|$ numerico")
    ejes[1].plot(t, coh_teo, "k--", lw=1, label="modelo dispersivo")
    ejes[1].set_xlabel("t (ns)")
    ejes[1].set_ylabel("coherencia del qubit")
    ejes[1].legend()
    guardar(fig, "fig6_fase.png")

    # Funcion Q de Husimi de los estados condicionales
    x = np.linspace(-3.8, 3.8, 121)
    X, Y = np.meshgrid(x, x)
    beta = (X + 1j * Y).ravel()
    B = np.array([coherente_sin_norma(b) for b in beta])
    fig, ejes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, tt in zip(ejes, (0, 50, 100)):
        i = np.argmin(abs(t - tt))
        Q = 0
        for bloque in (cg[i], ce[i]):
            Q = Q + np.abs(B.conj() @ (bloque / np.linalg.norm(bloque))) ** 2 / np.pi
        ax.pcolormesh(X, Y, Q.reshape(X.shape), shading="auto", cmap="magma")
        ax.set_title(f"t = {tt} ns")
        ax.set_aspect("equal")
        ax.set_xlabel(r"Re $\beta$")
    ejes[0].set_ylabel(r"Im $\beta$")
    guardar(fig, "fig7_husimi.png")


def coherente_sin_norma(beta):
    """Componentes <n|beta> para n <= Nmax (sin renormalizar)."""
    c = np.zeros(DIM_C, dtype=complex)
    c[0] = np.exp(-abs(beta) ** 2 / 2)
    for n in range(1, DIM_C):
        c[n] = c[n - 1] * beta / np.sqrt(n)
    return c


if __name__ == "__main__":
    main()
