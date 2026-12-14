#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Magnetización de Mn3NiN (111) mediante sobrerrelajación sucesiva (SOR)
=======================================================================
Física Computacional I

Campo medio clásico (función de Langevin) sobre una red de Kagome 2D
con condiciones periódicas. Unidades reducidas: kB = mu = 1, J = 1.

Uso:
    python kagome_sor.py            # todos los experimentos (lento, ~ decenas de min)
    python kagome_sor.py --quick    # versión rápida (pocas semillas) para probar
    python kagome_sor.py --only C1  # solo un experimento: C1, C2, C3 o C4

Salida: figuras fig1_omega.pdf ... fig7_campo_config.pdf (la Fig. 3 en dos archivos, 3a y 3b) en la carpeta figuras/
(opción --outdir) y las tablas por pantalla.
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SQ3 = np.sqrt(3.0)
J_DEF = 1.0
OUT = "figuras"          # carpeta de salida de las figuras (se crea si no existe)


# ---------------------------------------------------------------------------
# Parte A: red de Kagome
# ---------------------------------------------------------------------------
def build_kagome(L):
    """Lista de 4 vecinos por sitio. Índice n(i,j,s) = 3*(i*L + j) + s,
    con s = 0, 1, 2 para las subredes A, B, C (índices módulo L)."""
    idx = lambda i, j, s: 3 * ((i % L) * L + (j % L)) + s
    nb = [None] * (3 * L * L)
    for i in range(L):
        for j in range(L):
            nb[idx(i, j, 0)] = [idx(i, j, 1), idx(i - 1, j, 1),
                                idx(i, j, 2), idx(i, j - 1, 2)]
            nb[idx(i, j, 1)] = [idx(i, j, 0), idx(i + 1, j, 0),
                                idx(i, j, 2), idx(i + 1, j - 1, 2)]
            nb[idx(i, j, 2)] = [idx(i, j, 0), idx(i, j + 1, 0),
                                idx(i, j, 1), idx(i - 1, j + 1, 1)]
    return nb


def check_neighbors(nb):
    """Verifica 4 vecinos distintos por sitio y simetría de la relación."""
    ok = all(len(set(v)) == 4 for v in nb)
    ok &= all(i in nb[j] for i, v in enumerate(nb) for j in v)
    return ok


def positions(L):
    """Coordenadas (x, y) de cada sitio para graficar."""
    off = [(0.0, 0.0), (0.5, 0.0), (0.25, SQ3 / 4)]
    pos = np.zeros((3 * L * L, 2))
    for i in range(L):
        for j in range(L):
            for s in range(3):
                pos[3 * (i * L + j) + s] = (i + j / 2 + off[s][0],
                                            SQ3 / 2 * j + off[s][1])
    return pos


def triangles(L):
    """Lista de los 2L^2 triángulos (up y down) como ternas de índices."""
    idx = lambda i, j, s: 3 * ((i % L) * L + (j % L)) + s
    tri = []
    for i in range(L):
        for j in range(L):
            tri.append([idx(i, j, 0), idx(i, j, 1), idx(i, j, 2)])          # up
            tri.append([idx(i, j, 0), idx(i - 1, j, 1), idx(i, j - 1, 2)])  # down
    return np.array(tri)


# ---------------------------------------------------------------------------
# Parte B: SOR
# ---------------------------------------------------------------------------
def langevin(x):
    if x < 1e-6:
        return x / 3.0
    return (1.0 / np.tanh(x)) - (1.0 / x)


def init_state(N, L, mode="random", seed=42, noise=0.05):
    """mode='random': espines aleatorios de módulo 0,5 (enunciado).
    mode='q0': estado de 120 grados (A=0, B=120, C=240) con ruido."""
    rng = np.random.RandomState(seed)
    if mode == "random":
        ang = rng.uniform(0, 2 * np.pi, N)
        return np.column_stack((np.cos(ang), np.sin(ang))) * 0.5
    ang = np.array([(n % 3) * 2 * np.pi / 3 for n in range(N)])
    m = 0.5 * np.column_stack((np.cos(ang), np.sin(ang)))
    return m + noise * rng.randn(N, 2)


def solve_sor_kagome(neighbors, J=J_DEF, T=0.5, H_ext=np.array([0.0, 0.0]),
                     omega=1.2, tol=1e-6, max_iter=5000, seed=42,
                     mode="random", L=None):
    N = len(neighbors)
    if L is None:
        L = int(round(np.sqrt(N / 3)))
    m = init_state(N, L, mode, seed)

    for k in range(1, max_iter + 1):
        max_diff = 0.0
        for i in range(N):
            # 1. Campo efectivo con los valores más recientes (Gauss-Seidel)
            sum_nn = np.sum(m[neighbors[i]], axis=0)
            H_eff = -J * sum_nn + H_ext
            H_norm = np.linalg.norm(H_eff)

            # 2. Actualización Gauss-Seidel
            if H_norm > 1e-12:
                m_gs = langevin(H_norm / T) * (H_eff / H_norm)
            else:
                m_gs = np.zeros(2)

            # 3. Paso SOR
            m_new = (1.0 - omega) * m[i] + omega * m_gs
            diff = np.linalg.norm(m_new - m[i])
            if diff > max_diff:
                max_diff = diff
            m[i] = m_new

        if max_diff < tol:
            return m, k, True
    return m, max_iter, False


# ---------------------------------------------------------------------------
# Magnitudes y estadísticos
# ---------------------------------------------------------------------------
def net_magnetization(m):
    return m.mean(axis=0)


def mbar(m):
    return np.linalg.norm(m, axis=1).mean()


def tri_stats(m, tri):
    """Ángulos dentro de cada triángulo (grados) y |S_triángulo|."""
    ang, S = [], []
    for t in tri:
        a, b, c = m[t]
        for u, v in ((a, b), (b, c), (a, c)):
            den = np.linalg.norm(u) * np.linalg.norm(v)
            cosang = u @ v / den if den > 0 else 1.0
            ang.append(np.degrees(np.arccos(np.clip(cosang, -1, 1))))
        S.append(np.linalg.norm(a + b + c))
    return np.array(ang), np.array(S)


def mbar_theory(T, J=J_DEF):
    """Solución de m = L(2 J m / T) por bisección (0 si T >= 2J/3)."""
    if T >= 2 * J / 3:
        return 0.0
    f = lambda mm: mm - langevin(2 * J * mm / T)
    lo, hi = 1e-9, 1.0
    if f(lo) > 0:      # cerca de TN la raíz está muy cerca de cero
        lo = 1e-12
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Experimentos
# ---------------------------------------------------------------------------
def exp_C1(nb, L, n_seeds, max_iter):
    max_iter = min(max_iter, 5000)      # tope usado en la Tabla 1 del informe
    omegas = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.7, 1.75, 1.8, 1.85, 1.9, 2.0]
    print("\n== C1: iteraciones vs omega (T = 0,5) ==")
    print(f"{'omega':>6} {'media':>8} {'desv':>8} {'conv.':>6}")
    means, stds = [], []
    for w in omegas:
        its, nconv = [], 0
        for s in range(n_seeds):
            _, k, ok = solve_sor_kagome(nb, T=0.5, omega=w, seed=s,
                                        max_iter=max_iter, L=L)
            its.append(k)
            nconv += ok
        means.append(np.mean(its))
        stds.append(np.std(its))
        print(f"{w:6.2f} {means[-1]:8.0f} {stds[-1]:8.0f} {nconv:3d}/{n_seeds}")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.errorbar(omegas, means, yerr=stds, fmt="o-", capsize=3)
    ax.set_yscale("log")
    ax.axvspan(1.9, 2.05, color="0.85")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel("iteraciones hasta converger")
    ax.set_title(rf"$T=0{{,}}5$, $L={L}$, media de {n_seeds} semillas")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_omega.pdf"))
    plt.close(fig)

    # dependencia con T
    print("\n== C1b: iteraciones vs omega para distintas T ==")
    Ts = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65]
    oms = [0.6, 1.0, 1.2, 1.4, 1.6, 1.8]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for T in Ts:
        row = []
        for w in oms:
            its, good = [], True
            for s in range(max(2, n_seeds // 4)):
                _, k, ok = solve_sor_kagome(nb, T=T, omega=w, seed=s,
                                            max_iter=max_iter, L=L)
                good &= ok
                its.append(k)
            row.append(np.mean(its) if good else np.nan)
        print(f"T={T:5.2f}: " + "  ".join(
            f"{w}:{('div.' if np.isnan(v) else int(v))}" for w, v in zip(oms, row)))
        ax.plot(oms, row, "o-", label=f"T={T}")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel("iteraciones (media)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_omega_T.pdf"))
    plt.close(fig)


def quiver_plot(ax, m, pos, title):
    cols = np.array(["tab:red", "tab:green", "tab:blue"])
    s = np.arange(len(m)) % 3
    ax.quiver(pos[:, 0], pos[:, 1], m[:, 0], m[:, 1], color=cols[s],
              angles="xy", scale_units="xy", scale=2.5, width=0.006)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)


def exp_C2(nb, L, n_seeds, max_iter):
    print("\n== C2: estado magnético (T = 0,5, omega = 1,8) ==")
    N = 3 * L * L
    pos, tri = positions(L), triangles(L)
    res = {}
    for mode in ("random", "q0"):
        seeds = range(n_seeds) if mode == "random" else range(3)
        Ms, mb, frac, Sm = [], [], [], []
        for sd in seeds:
            m, k, ok = solve_sor_kagome(nb, T=0.5, omega=1.8, seed=sd,
                                        max_iter=max_iter, mode=mode, L=L)
            ang, S = tri_stats(m, tri)
            Ms.append(np.linalg.norm(net_magnetization(m)))
            mb.append(mbar(m))
            frac.append(np.mean(np.abs(ang - 120) < 5))
            Sm.append(S.mean())
        print(f"{mode:7s}: |M| = {np.mean(Ms):.2e}  mbar = {np.mean(mb):.4f}  "
              f"frac(+-5 deg) = {100*np.mean(frac):.0f}%  <|S|> = {np.mean(Sm):.3f}")
        res[mode] = solve_sor_kagome(nb, T=0.5, omega=1.8, seed=42,
                                     max_iter=max_iter, mode=mode, L=L)[0]
    print(f"mbar teórico = {mbar_theory(0.5):.4f}")

    for name, key, title in (
            ("fig3a_quiver_aleatoria.pdf", "random", "Inicialización aleatoria (semilla 42)"),
            ("fig3b_quiver_q0.pdf", "q0", r"Inicialización $q=0$ (120° + ruido)")):
        fig, ax = plt.subplots(figsize=(4.6, 3.1))
        quiver_plot(ax, res[key], pos, title)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name))
        plt.close(fig)

    ang, _ = tri_stats(res["random"], tri)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.hist(ang, bins=40)
    ax.axvline(120, color="r", ls="--")
    ax.set_xlabel("ángulo entre espines de un mismo triángulo (°)")
    ax.set_ylabel("frecuencia")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_hist_angulos.pdf"))
    plt.close(fig)


def exp_C3(nb, L, n_seeds, max_iter):
    print("\n== C3: mbar(T) y temperatura de Néel ==")
    Ts = sorted(set([0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.62, 0.64, 0.65, 0.66,
                     0.67, 0.68, 0.7, 0.75, 0.8, 1.0, 1.5, 2.0, 2.5]))
    mb, er = [], []
    for T in Ts:
        w = 1.8 if T >= 0.4 else 1.4        # 1,8 diverge a T bajo
        vals = [mbar(solve_sor_kagome(nb, T=T, omega=w, seed=s,
                                      max_iter=max_iter, L=L)[0])
                for s in range(n_seeds)]
        mb.append(np.mean(vals))
        er.append(np.std(vals))
        print(f"T={T:5.2f}  mbar(SOR) = {mb[-1]:.3f}   teoría = {mbar_theory(T):.3f}")
    # Ajuste de mbar^2 lineal en T cerca de TN
    sel = [(T, v) for T, v in zip(Ts, mb) if 0.62 <= T <= 0.66]
    if len(sel) >= 2:
        t, v = np.array(sel).T
        a, b = np.polyfit(t, v ** 2, 1)
        print(f"Ajuste mbar^2 = a T + b: pendiente = {a:.2f} (teoría -2,5); "
              f"TN = {-b / a:.3f} (teoría 2/3)")

    Tf = np.linspace(0.1, 0.666, 200)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(Tf, [mbar_theory(T) for T in Tf], label=r"$m=\mathcal{L}(2Jm/T)$")
    ax.errorbar(Ts, mb, yerr=er, fmt="o", ms=4, capsize=2, label=f"SOR (L={L})")
    ax.axvline(2 / 3, color="k", ls=":")
    ax.text(2 / 3 + 0.03, 0.9, r"$T_N=2J/3$")
    ax.set_xlabel("T")
    ax.set_ylabel(r"$\bar m$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_mbar_T.pdf"))
    plt.close(fig)


def exp_C4(nb, L, n_seeds, max_iter):
    print("\n== C4: respuesta a campo externo (T = 0,5, omega = 1,8) ==")
    Hs = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    Mx = []
    for H in Hs:
        vals, its = [], []
        for s in range(n_seeds):
            m, k, ok = solve_sor_kagome(nb, T=0.5, omega=1.8, seed=s,
                                        H_ext=np.array([H, 0.0]),
                                        max_iter=max_iter, L=L)
            vals.append(net_magnetization(m)[0])
            its.append(k)
        Mx.append(np.mean(vals))
        chi = Mx[-1] / H if H > 0 else float("nan")
        print(f"Hx={H:4.2f}  Mx = {Mx[-1]:.4f}  chi = {chi:.3f}  "
              f"iter(media) = {np.mean(its):.0f}")
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(Hs, Mx, "o-")
    ax.set_xlabel(r"$H_x$")
    ax.set_ylabel(r"$M_x$")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig6_respuesta_campo.pdf"))
    plt.close(fig)

    m, _, _ = solve_sor_kagome(nb, T=0.5, omega=1.8, seed=42,
                               H_ext=np.array([0.2, 0.0]),
                               max_iter=max_iter, L=L)
    print(f"Hext=(0,2;0): M = {net_magnetization(m)}, mbar = {mbar(m):.4f}")
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    quiver_plot(ax, m, positions(L), r"$H_{ext}=(0{,}2;\,0)$, $T=0{,}5$")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig7_campo_config.pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["C1", "C2", "C3", "C4"])
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--outdir", default="figuras")
    args = ap.parse_args()
    global OUT
    OUT = args.outdir
    os.makedirs(OUT, exist_ok=True)

    L = args.L
    nb = build_kagome(L)
    assert check_neighbors(nb), "lista de vecinos inconsistente"
    print(f"Red de Kagome: L = {L}, N = {3*L*L} sitios, vecinos verificados.")

    n_seeds = 3 if args.quick else 20
    max_iter = 1500 if args.quick else 20000
    jobs = {"C1": exp_C1, "C2": exp_C2, "C3": exp_C3, "C4": exp_C4}
    for name, fn in jobs.items():
        if args.only in (None, name):
            fn(nb, L, n_seeds if name != "C3" else max(3, n_seeds // 4), max_iter)


if __name__ == "__main__":
    main()
