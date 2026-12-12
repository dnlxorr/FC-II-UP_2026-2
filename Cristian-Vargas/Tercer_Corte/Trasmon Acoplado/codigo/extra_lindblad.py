# -*- coding: utf-8 -*-
"""Extension opcional: ecuacion maestra de Lindblad (decoherencia)."""
import numpy as np
import matplotlib.pyplot as plt
from comun import *

# El enunciado NO fija estas tasas: son valores supuestos, cambielos libremente.
KAPPA = DOS_PI * 1.0e-3      # perdida de fotones (kappa/2pi = 1 MHz)
GAMMA1 = DOS_PI * 0.1e-3     # relajacion del qubit (gamma1/2pi = 0.1 MHz)


def lindblad(H, rho0, t_final, dt, kappa=KAPPA, gamma=GAMMA1):
    saltos = [np.sqrt(kappa) * A, np.sqrt(gamma) * SM]
    # H_ef = H - (i/2) sum L^+L  agrupa el conmutador y el anticonmutador
    H_ef = H - 0.5j * sum(L.conj().T @ L for L in saltos)

    def derivada(rho):
        M = -1j * (H_ef @ rho)
        d = M + M.conj().T
        for L in saltos:
            d = d + L @ rho @ L.conj().T
        return d

    return rk4(derivada, rho0, t_final, dt)


def traza(rho_t, O):
    return np.einsum("ij,tji->t", O, rho_t)


def main():
    casos = [
        ("Resonante |e,0>", WQ, np.kron(ket_e, fock(0)), 50.0),
        ("Colapso y resurgimiento", WQ, np.kron(ket_e, coherente(2.0)), 150.0),
        ("Dispersivo: coherencia", DOS_PI * 6.0,
         np.kron((ket_g + ket_e) / np.sqrt(2), coherente(2.0)), 200.0),
    ]
    fig, ejes = plt.subplots(3, 1, figsize=(9, 8))
    for ax, (nombre, wr, psi0, tf) in zip(ejes, casos):
        H = H_JC(wr, marco=wr)
        rho0 = np.outer(psi0, psi0.conj())
        t, psi = evolucion_schrodinger(H, psi0, tf, 0.02)
        _, rho = lindblad(H, rho0, tf, 0.02)
        if "Dispersivo" in nombre:
            ideal = np.abs(np.sum(psi[:, DIM_C:] * psi[:, :DIM_C].conj(), axis=1))
            real_ = np.abs(traza(rho, SM))          # Tr(sigma_- rho) = rho_eg
            ax.set_ylabel(r"$|\rho_{eg}|$")
        else:
            ideal = esperado(psi, PE).real
            real_ = traza(rho, PE).real
            ax.set_ylabel(r"$P_e$")
        ax.plot(t, ideal, lw=1, label="unitaria")
        ax.plot(t, real_, lw=1, label="Lindblad")
        ax.set_title(nombre)
        ax.legend(loc="upper right")
        tr = np.einsum("tii->t", rho).real
        minimo = np.linalg.eigvalsh(rho[-1]).min()
        print(f"{nombre:26s} max|Tr-1|={np.max(abs(tr - 1)):.1e} autovalor_min(final)={minimo:.1e} "
              f"valor final unit.={ideal[-1]:.4f} Lindblad={real_[-1]:.4f} max_Lind_ultimos={real_[-len(t)//5:].max():.4f}")
    ejes[-1].set_xlabel("t (ns)")
    guardar(fig, "fig8_lindblad.png")

    # Prueba del codigo: con g = 0 las soluciones son exponenciales exactas
    H0 = H_JC(WQ, g=0.0, marco=WQ)
    psi0 = np.kron(ket_e, coherente(2.0))
    t, rho = lindblad(H0, np.outer(psi0, psi0.conj()), 100.0, 0.02)
    print(f"prueba g=0: err Pe = {np.max(abs(traza(rho, PE).real - np.exp(-GAMMA1 * t))):.1e}, "
          f"err <n> = {np.max(abs(traza(rho, NUM).real - 4 * np.exp(-KAPPA * t))):.1e}")


if __name__ == "__main__":
    main()
