# -*- coding: utf-8 -*-
"""Fase 1: espectro del transmon por diferencias finitas (frontera periodica)."""
import numpy as np
import matplotlib.pyplot as plt
from comun import guardar

N = 200                                   # puntos de la malla
EC = 1.0                                  # todas las energias en unidades de E_C


def H_centradas(EJ, ng, N=N):
    """Diferencias centradas directas sobre la ecuacion (2)."""
    h = 2 * np.pi / N
    phi = -np.pi + h * np.arange(N)       # intervalo [-pi, pi): pi no se repite
    diag = 8 * EC / h**2 + 4 * EC * ng**2 - EJ * np.cos(phi)
    sup = -4 * EC / h**2 + 4j * EC * ng / h          # elemento (j, j+1)
    H = np.diag(diag).astype(complex)
    for j in range(N):
        k = (j + 1) % N                   # el modulo impone la periodicidad
        H[j, k] += sup
        H[k, j] += np.conj(sup)           # garantiza hermiticidad
    return H


def H_covariante(EJ, ng, N=N):
    """Diferencias centradas covariantes (sustitucion de Peierls)."""
    h = 2 * np.pi / N
    phi = -np.pi + h * np.arange(N)
    diag = 8 * EC / h**2 - EJ * np.cos(phi)
    sup = -4 * EC / h**2 * np.exp(-1j * ng * h)
    H = np.diag(diag).astype(complex)
    for j in range(N):
        k = (j + 1) % N
        H[j, k] += sup
        H[k, j] += np.conj(sup)
    return H


def H_carga(EJ, ng, ncut=20):
    """Referencia independiente: base de carga |n>, n = -ncut..ncut."""
    n = np.arange(-ncut, ncut + 1)
    salto = -EJ / 2 * np.ones(2 * ncut)
    return np.diag(4 * EC * (n - ng) ** 2) + np.diag(salto, 1) + np.diag(salto, -1)


def niveles(H, k=4):
    return np.linalg.eigvalsh(H)[:k]      # eigvalsh: matriz hermitica, orden creciente


def dispersion(constructor, EJ, m):
    """|E_m(ng=0.5) - E_m(ng=0)|."""
    return abs(niveles(constructor(EJ, 0.5))[m] - niveles(constructor(EJ, 0.0))[m])


def koch(EJ, m):
    """Formula asintotica (Koch et al., 2007) de la dispersion pico a pico."""
    from math import factorial
    return (EC * 2 ** (4 * m + 5) / factorial(m) * np.sqrt(2 / np.pi)
            * (EJ / (2 * EC)) ** (m / 2 + 0.75) * np.exp(-np.sqrt(8 * EJ / EC)))


def main():
    razones = [1, 10, 50]
    ng_lista = np.linspace(-0.5, 0.5, 101)
    datos = {r: np.array([niveles(H_covariante(r, ng)) for ng in ng_lista]) for r in razones}

    # --- Figura 1: niveles frente a ng (referidos al minimo de E0, en unidades de E01)
    fig, ejes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, r in zip(ejes, razones):
        E = datos[r]
        E01_0 = E[50, 1] - E[50, 0]
        for m in range(4):
            ax.plot(ng_lista, (E[:, m] - E[:, 0].min()) / E01_0, label=f"$E_{m}$")
        ax.set_title(f"$E_J/E_C={r}$")
        ax.set_xlabel("$n_g$")
    ejes[0].set_ylabel(r"$(E_m-E_0^{min})/E_{01}(n_g=0)$")
    ejes[0].legend()
    guardar(fig, "fig1_niveles.png")

    # --- Figura 2: omega_01 y anarmonicidad
    fig, ejes = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True)
    for j, r in enumerate(razones):
        E = datos[r]
        w01 = E[:, 1] - E[:, 0]
        alfa = (E[:, 2] - E[:, 1]) - w01
        ejes[0, j].plot(ng_lista, w01)
        ejes[1, j].plot(ng_lista, alfa, color="C3")
        ejes[0, j].set_title(f"$E_J/E_C={r}$")
        ejes[1, j].set_xlabel("$n_g$")
        for i in range(2):
            ejes[i, j].ticklabel_format(useOffset=False, axis="y")
    ejes[0, 0].set_ylabel(r"$\hbar\omega_{01}/E_C$")
    ejes[1, 0].set_ylabel(r"$\alpha/E_C$")
    guardar(fig, "fig2_anarmonicidad.png")

    print("=== Tabla de resultados (N=200, energias en E_C) ===")
    for r in razones:
        for ng in (0.0, 0.25, 0.5):
            E = niveles(H_covariante(r, ng))
            w01 = E[1] - E[0]
            alfa = (E[2] - E[1]) - w01
            print(f"EJ/EC={r:3d} ng={ng:4.2f} E={np.round(E, 5)} w01={w01:.5f} "
                  f"alfa={alfa:.5f} alfa/w01={alfa / w01:.4f}")

    print("\n=== Dispersion de carga |E_m(0.5)-E_m(0)| ===")
    for r in razones:
        for m in range(4):
            print(f"EJ/EC={r:3d} m={m}: covariante={dispersion(H_covariante, r, m):.4e} "
                  f"centradas={dispersion(H_centradas, r, m):.4e} "
                  f"carga={dispersion(H_carga, r, m):.4e} Koch={koch(r, m):.4e}")

    print("\n=== Error maximo frente a la base de carga (4 niveles, varios ng) ===")
    for nombre, f in (("centradas", H_centradas), ("covariante", H_covariante)):
        for n_pts in (100, 200, 400):
            err = max(np.max(np.abs(niveles(f(r, ng, n_pts)) - niveles(H_carga(r, ng))))
                      for r in razones for ng in (0.0, 0.25, 0.5))
            print(f"{nombre:10s} N={n_pts}: {err:.3e}")

    # --- Figura 3: supresion exponencial
    rr = np.arange(1, 81, 3)
    d_cov = [dispersion(H_covariante, r, 0) for r in rr]
    d_cen = [dispersion(H_centradas, r, 0) for r in rr]
    alfas = []
    for r in rr:
        E = niveles(H_covariante(r, 0.0))
        alfas.append(E[2] - 2 * E[1] + E[0])
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
    ejes[0].semilogy(rr, d_cov, "o", label="DF covariantes")
    ejes[0].semilogy(rr, d_cen, "s", ms=4, label="DF centradas directas")
    ejes[0].semilogy(rr[2:], koch(rr[2:], 0), "k--", label="Koch (asintotica)")
    ejes[0].set_xlabel("$E_J/E_C$")
    ejes[0].set_ylabel(r"dispersion de $E_0$ ($E_C$)")
    ejes[0].legend()
    sel = rr >= 10
    ejes[1].plot(rr[sel], np.array(alfas)[sel], "o-")
    ejes[1].axhline(-1, color="k", ls="--", label=r"$\alpha=-E_C$")
    ejes[1].set_xlabel("$E_J/E_C$")
    ejes[1].set_ylabel(r"$\alpha/E_C$ ($n_g=0$)")
    ejes[1].legend()
    guardar(fig, "fig3_supresion.png")


if __name__ == "__main__":
    main()
