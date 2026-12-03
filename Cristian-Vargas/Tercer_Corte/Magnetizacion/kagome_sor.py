# -*- coding: utf-8 -*-
"""
Actividad Computacional: magnetizacion en Mn3NiN (111) con SOR
==============================================================

Resuelve las ecuaciones autoconsistentes de campo medio clasico en una red de
Kagome 2D (plano (111) de la antiperovskita Mn3NiN) con el metodo de
Sobrerelajacion Sucesiva (SOR).

Estructura del script (sigue el enunciado del taller):

  Parte A  construir_kagome()        red de Kagome, 3 subredes, 4 vecinos, PBC
  Parte B  solve_sor_kagome()        ciclo SOR (codigo base del enunciado)
  Parte C  experimentos C1 ... C4    omega optimo, estado 120 grados,
                                     curva m(T) y respuesta a campo externo
  Extras   C5, C6                    analisis lineal (radio espectral) y
                                     omega optimo vs T (critical slowing down)

Como ejecutarlo:   python kagome_sor.py
Salidas (en la carpeta "resultados_sor_kagome" junto a este archivo):
  figuras .png y un resumen de texto "resumen_resultados.txt".

Unidades reducidas: k_B = 1, mu = 1 y J = 1 (la temperatura se mide en J/k_B).
"""

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

# ---------------------------------------------------------------------------
# Opciones generales
# ---------------------------------------------------------------------------
MOSTRAR_FIGURAS = False      # True para abrir las ventanas de matplotlib
if not MOSTRAR_FIGURAS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Si omega >= 2 la iteracion puede divergir: se detecta con isfinite() dentro del
# solver, asi que se silencian los avisos de overflow de NumPy.
np.seterr(over="ignore", invalid="ignore")

# Evita errores de codificacion al imprimir en consolas de Windows (cp1252)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# Carpeta de salida RELATIVA a la ubicacion de este archivo (sin rutas absolutas)
CARPETA_SALIDA = Path(__file__).resolve().parent / "resultados_sor_kagome"
CARPETA_SALIDA.mkdir(exist_ok=True)

# Parametros del taller
L = 6                         # supercelda L x L celdas -> N = 3 L^2 sitios
J = 1.0                       # intercambio antiferromagnetico (J > 0)
T_BASE = 0.5                  # temperatura de los experimentos C1, C2 y C4
TOL = 1e-6                    # criterio de convergencia
MAX_ITER = 5000               # maximo de iteraciones (enunciado)
OMEGAS = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]
OMEGAS_EXTRA = [1.9, 2.0, 2.1]      # para ubicar el umbral de inestabilidad
MAX_ITER_T = 20000            # max_iter para barridos en T y con campo (mas lentos)
SEMILLAS = [42, 7, 123, 2024, 99, 1, 2, 3, 4, 5]   # 42 es la semilla del codigo base
H_CAMPO = np.array([0.2, 0.0])      # campo externo del experimento C4

# Paleta (colores distinguibles tambien para daltonismo)
AZUL, NARANJA, AQUA, GRIS = "#257de0", "#f47230", "#00b894", "#666666"
COLOR_SUB = [AZUL, NARANJA, AQUA]
NOMBRE_SUB = ["A", "B", "C"]

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.titlesize": 10.5, "legend.frameon": False,
})

LINEAS_RESUMEN = []


def reportar(texto=""):
    """Imprime en consola y guarda la linea en el resumen de texto."""
    print(texto)
    LINEAS_RESUMEN.append(texto)


# ===========================================================================
# PARTE A. Construccion de la red de Kagome (plano 111)
# ===========================================================================
def construir_kagome(L):
    """
    Supercelda L x L de la red de Kagome con condiciones de frontera periodicas.

    Vectores base de la red triangular subyacente:
        a1 = (1, 0),   a2 = (1/2, sqrt(3)/2)
    Tres atomos de Mn por celda unitaria:
        A: (0, 0)   B: a1/2   C: a2/2
    Indice de sitio: i = 3 * (n1 * L + n2) + s, con s = 0, 1, 2 para A, B, C.

    Cada sitio pertenece a dos triangulos (uno "hacia arriba" y uno "hacia
    abajo") y por eso tiene 4 primeros vecinos.

      Triangulo arriba (misma celda):        A(n1,n2), B(n1,n2), C(n1,n2)
      Triangulo abajo (comparte vertices):   B(n1,n2), A(n1+1,n2), C(n1+1,n2-1)

    Devuelve: pos (N,2), sub (N,), vecinos (N,4), triangulos (2L^2, 3), a1, a2
    """
    a1 = np.array([1.0, 0.0])
    a2 = np.array([0.5, np.sqrt(3.0) / 2.0])
    r_sub = [np.zeros(2), 0.5 * a1, 0.5 * a2]
    A, B, C = 0, 1, 2
    N = 3 * L * L

    def idx(n1, n2, s):
        return 3 * ((n1 % L) * L + (n2 % L)) + s      # % L = frontera periodica

    pos = np.zeros((N, 2))
    sub = np.zeros(N, dtype=int)
    vecinos = np.zeros((N, 4), dtype=int)
    triangulos = []

    for n1 in range(L):
        for n2 in range(L):
            for s in range(3):
                i = idx(n1, n2, s)
                pos[i] = n1 * a1 + n2 * a2 + r_sub[s]
                sub[i] = s

            # vecinos de cada subred (2 del triangulo arriba + 2 del abajo)
            vecinos[idx(n1, n2, A)] = [idx(n1, n2, B), idx(n1, n2, C),
                                       idx(n1 - 1, n2, B), idx(n1, n2 - 1, C)]
            vecinos[idx(n1, n2, B)] = [idx(n1, n2, A), idx(n1, n2, C),
                                       idx(n1 + 1, n2, A), idx(n1 + 1, n2 - 1, C)]
            vecinos[idx(n1, n2, C)] = [idx(n1, n2, A), idx(n1, n2, B),
                                       idx(n1 - 1, n2 + 1, B), idx(n1, n2 + 1, A)]

            # los dos triangulos asociados a la celda (n1, n2)
            triangulos.append([idx(n1, n2, A), idx(n1, n2, B), idx(n1, n2, C)])
            triangulos.append([idx(n1, n2, B), idx(n1 + 1, n2, A),
                               idx(n1 + 1, n2 - 1, C)])

    return pos, sub, vecinos, np.array(triangulos), a1, a2


def distancia_minima(p, q, L, a1, a2):
    """Distancia entre dos puntos usando la imagen periodica mas cercana."""
    d = q - p
    mejor = np.inf
    for u in (-1, 0, 1):
        for v in (-1, 0, 1):
            mejor = min(mejor, np.linalg.norm(d + u * L * a1 + v * L * a2))
    return mejor


def verificar_red(pos, vecinos, L, a1, a2):
    """Comprueba que la lista de vecinos es geometricamente correcta."""
    N = len(pos)
    assert vecinos.shape == (N, 4), "cada sitio debe tener 4 vecinos"
    for i in range(N):
        assert len(set(vecinos[i])) == 4, "vecinos repetidos"
        for j in vecinos[i]:
            d = distancia_minima(pos[i], pos[j], L, a1, a2)
            assert abs(d - 0.5) < 1e-12, "distancia a primer vecino != 1/2"
            assert i in vecinos[j], "la relacion de vecindad debe ser simetrica"
    return True


# ===========================================================================
# PARTE B. Metodo SOR (codigo base del enunciado, con 2 argumentos opcionales)
# ===========================================================================
def langevin(x):
    """Funcion de Langevin L(x) = coth(x) - 1/x (con serie de Taylor si x ~ 0)."""
    if x < 1e-6:
        return x / 3.0
    return (1.0 / np.tanh(x)) - (1.0 / x)


def solve_sor_kagome(neighbors, J=1.0, T=0.5, H_ext=np.array([0.0, 0.0]),
                     omega=1.2, tol=1e-6, max_iter=5000, seed=42, amp0=0.5, m_inicial=None):
    """
    Ciclo SOR para las ecuaciones autoconsistentes de campo medio.
    Devuelve (m, iteraciones, convergio).  `seed`, `amp0` y `m_inicial` solo
    permiten variar la condicion inicial; con seed=42, amp0=0.5 y
    m_inicial=None es exactamente el codigo base del taller.
    """
    N = len(neighbors)
    # Inicializacion aleatoria de vectores de magnetizacion 2D
    np.random.seed(seed)
    angles = np.random.uniform(0, 2 * np.pi, N)
    m = np.column_stack((np.cos(angles), np.sin(angles))) * amp0
    if m_inicial is not None:
        m = np.array(m_inicial, dtype=float).copy()

    for k in range(1, max_iter + 1):
        max_diff = 0.0
        for i in range(N):
            # 1. Campo efectivo usando los valores mas recientes (Gauss-Seidel)
            sum_nn = np.sum(m[neighbors[i]], axis=0)
            H_eff = -J * sum_nn + H_ext
            H_norm = np.linalg.norm(H_eff)

            # 2. Actualizacion Gauss-Seidel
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

        if not np.isfinite(max_diff):      # el metodo diverge (p. ej. omega >= 2)
            return m, k, False
        if max_diff < tol:
            return m, k, True
    return m, max_iter, False


def sor_con_respaldo(neighbors, omega_pref, **kw):
    """
    Intenta resolver con omega_pref; si no converge reintenta con omega = 1.0
    (Gauss-Seidel) y luego con omega = 0.6.  Devuelve (m, iter, convergio, omega_usado).
    """
    for w in (omega_pref, 1.0, 0.6):
        m, k, ok = solve_sor_kagome(neighbors, omega=w, **kw)
        if ok:
            return m, k, ok, w
    return m, k, ok, w


def jacobi_kagome(neighbors, J=1.0, T=0.5, H_ext=np.array([0.0, 0.0]),
                  omega=1.0, tol=1e-6, max_iter=5000, seed=42, amp0=0.5):
    """
    Metodo de Jacobi (con relajacion omega opcional) para las mismas ecuaciones:
    en cada iteracion TODOS los campos efectivos se calculan con los valores de la
    iteracion anterior (no se reutilizan los ya actualizados).  Se usa solo para
    comparar con Gauss-Seidel y SOR.  Devuelve (m, iteraciones, convergio).
    """
    N = len(neighbors)
    np.random.seed(seed)
    angles = np.random.uniform(0, 2 * np.pi, N)
    m = np.column_stack((np.cos(angles), np.sin(angles))) * amp0
    for k in range(1, max_iter + 1):
        H_eff = -J * m[neighbors].sum(axis=1) + H_ext          # solo valores viejos
        H_norm = np.linalg.norm(H_eff, axis=1)
        x = np.maximum(H_norm / T, 1e-6)
        Lx = np.where(H_norm / T < 1e-6, (H_norm / T) / 3.0,
                      1.0 / np.tanh(x) - 1.0 / x)
        m_gs = np.where(H_norm[:, None] > 1e-12,
                        Lx[:, None] * H_eff / np.maximum(H_norm, 1e-12)[:, None], 0.0)
        m_new = (1.0 - omega) * m + omega * m_gs
        max_diff = np.max(np.linalg.norm(m_new - m, axis=1))
        m = m_new
        if not np.isfinite(max_diff):
            return m, k, False
        if max_diff < tol:
            return m, k, True
    return m, max_iter, False


# ===========================================================================
# Observables
# ===========================================================================
def magnetizacion_neta(m):
    """M = (1/N) sum_i m_i  (suma VECTORIAL)."""
    return m.mean(axis=0)


def magnetizacion_local(m):
    """m_barra = (1/N) sum_i |m_i|  (promedio de MODULOS)."""
    return np.linalg.norm(m, axis=1).mean()


def angulo(u, v, umbral=1e-3):
    """Angulo entre dos vectores en grados (nan si alguno es casi nulo)."""
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < umbral or nv < umbral:
        return np.nan
    c = np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def angulos_en_celdas(m, L):
    """Angulos AB, BC, CA entre las subredes de la MISMA celda, promediados."""
    ab, bc, ca = [], [], []
    for c in range(L * L):
        a, b, cc = m[3 * c], m[3 * c + 1], m[3 * c + 2]
        ab.append(angulo(a, b)); bc.append(angulo(b, cc)); ca.append(angulo(cc, a))
    return np.nanmean(ab), np.nanmean(bc), np.nanmean(ca)


def angulos_en_triangulos(m, triangulos):
    """Angulo medio entre pares de espines de cada triangulo (arriba y abajo)
    y suma vectorial media por triangulo, relativa a |m| medio."""
    angs, sumas = [], []
    for t in triangulos:
        u, v, w = m[t[0]], m[t[1]], m[t[2]]
        angs += [angulo(u, v), angulo(v, w), angulo(w, u)]
        sumas.append(np.linalg.norm(u + v + w))
    angs = np.array(angs)
    ml = magnetizacion_local(m)
    rel = np.mean(sumas) / ml if ml > 1e-3 else np.nan
    return np.nanmean(angs), np.nanstd(angs), rel


def angulo_subredes_promedio(m, sub):
    """Angulo entre los vectores promedio de las subredes (sobre toda la red)."""
    mA, mB, mC = (m[sub == s].mean(axis=0) for s in range(3))
    return angulo(mA, mB), angulo(mB, mC), angulo(mC, mA), \
        [np.linalg.norm(x) for x in (mA, mB, mC)]


def m_autoconsistente(T, J=1.0):
    """
    Modulo |m| de los estados de 120 grados (cada triangulo suma cero):
    ahi H_eff,i = 2 J m_i, de modo que m = L(2 J m / T).  Se resuelve por
    biseccion; devuelve 0 si T >= T_N^MF = 2J/3.
    """
    if T >= 2.0 * J / 3.0:
        return 0.0
    f = lambda m: langevin(2.0 * J * m / T) - m
    lo, hi = 1e-9, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ===========================================================================
# Graficas auxiliares
# ===========================================================================
def guardar(fig, nombre):
    ruta = CARPETA_SALIDA / nombre
    fig.savefig(ruta, bbox_inches="tight")
    if not MOSTRAR_FIGURAS:
        plt.close(fig)
    return ruta


def dibujar_enlaces(ax, pos, vecinos, L, a1, a2, color="#bbbbbb", lw=0.7):
    """Dibuja los enlaces a primeros vecinos (omite los que cruzan la frontera)."""
    for i in range(len(pos)):
        for j in vecinos[i]:
            if j > i and np.linalg.norm(pos[j] - pos[i]) < 0.55:
                ax.plot(*zip(pos[i], pos[j]), color=color, lw=lw, zorder=1)


def figura_red(pos, sub, vecinos, L, a1, a2):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    dibujar_enlaces(ax, pos, vecinos, L, a1, a2)
    for s in range(3):
        ax.scatter(*pos[sub == s].T, s=38, color=COLOR_SUB[s], zorder=3,
                   label=f"subred {NOMBRE_SUB[s]}", edgecolor="white", lw=0.6)
    # celda unitaria resaltada
    O = np.zeros(2)
    celda = np.array([O, a1, a1 + a2, a2, O])
    ax.plot(celda[:, 0], celda[:, 1], color="#191919", lw=1.1, ls="--",
            zorder=2, label="celda unitaria")
    ax.annotate("", xy=a1, xytext=O, arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.annotate("", xy=a2, xytext=O, arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.text(0.55, -0.12, r"$\mathbf{a}_1$", fontsize=11)
    ax.text(0.12, 0.55, r"$\mathbf{a}_2$", fontsize=11)
    ax.set_aspect("equal"); ax.grid(False)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"Red de Kagome: supercelda {L}x{L} (N = {len(pos)} sitios de Mn)")
    ax.legend(loc="upper right", fontsize=8)
    return guardar(fig, "fig_red_kagome.png")


def figura_quiver(ax, pos, m, sub, vecinos, L, a1, a2, titulo):
    dibujar_enlaces(ax, pos, vecinos, L, a1, a2)
    for s in range(3):
        sel = sub == s
        ax.quiver(pos[sel, 0], pos[sel, 1], m[sel, 0], m[sel, 1],
                  color=COLOR_SUB[s], pivot="mid", angles="xy",
                  scale_units="xy", scale=1.8, width=0.006, zorder=3,
                  label=f"subred {NOMBRE_SUB[s]}")
    ax.set_aspect("equal"); ax.grid(False)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title(titulo)


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    t_inicio = time.time()
    reportar("=" * 72)
    reportar("ACTIVIDAD COMPUTACIONAL: SOR EN LA RED DE KAGOME DEL Mn3NiN (111)")
    reportar("=" * 72)

    # ---------------- Parte A --------------------------------------------
    pos, sub, vecinos, triangulos, a1, a2 = construir_kagome(L)
    N = len(pos)
    verificar_red(pos, vecinos, L, a1, a2)
    reportar(f"\n[Parte A] Supercelda {L}x{L}: N = {N} sitios, "
             f"{len(triangulos)} triangulos, 4 vecinos por sitio.")
    reportar("          Verificacion geometrica: todas las distancias a primeros "
             "vecinos = 1/2 y la vecindad es simetrica (OK).")
    figura_red(pos, sub, vecinos, L, a1, a2)

    # ---------------- C1: optimizacion de omega ----------------------------
    reportar(f"\n[C1] Iteraciones hasta convergencia, T = {T_BASE}, H_ext = 0, "
             f"tol = {TOL}, max_iter = {MAX_ITER}")
    reportar("     omega | " + " ".join(f"s={s:<5d}" for s in SEMILLAS)
             + " | media (convergidas)  | convergieron")
    iters = {}      # (omega, semilla) -> (k, ok)
    for w in OMEGAS:
        fila = []
        for s in SEMILLAS:
            _, k, ok = solve_sor_kagome(vecinos, J=J, T=T_BASE, omega=w,
                                        tol=TOL, max_iter=MAX_ITER, seed=s)
            iters[(w, s)] = (k, ok)
            fila.append((k, ok))
        ks_ok = [k for k, ok in fila if ok]
        media = np.mean(ks_ok) if ks_ok else np.nan
        txt = " ".join((f"{k:<7d}" if ok else f"{k:<4d}(X)") for k, ok in fila)
        reportar(f"     {w:4.1f}  | {txt} | {media:10.1f}          | "
                 f"{len(ks_ok)}/{len(SEMILLAS)}")

    # omega_opt: menor media de iteraciones entre los omega que convergen en TODAS las semillas
    candidatos = []
    for w in OMEGAS:
        ks = [iters[(w, s)] for s in SEMILLAS]
        if all(ok for _, ok in ks):
            candidatos.append((np.mean([k for k, _ in ks]), w))
    omega_opt = min(candidatos)[1] if candidatos else 1.0
    reportar(f"     --> omega_opt = {omega_opt} (menor media de iteraciones entre los "
             f"omega que convergen con todas las semillas)")
    no_conv = [w for w in OMEGAS
               if not all(iters[(w, s)][1] for s in SEMILLAS)]
    reportar(f"     omega con al menos una semilla sin converger en {MAX_ITER} "
             f"iteraciones: {no_conv if no_conv else 'ninguno'}")

    reportar("     Umbral de estabilidad con omega mayores (T = %.2f, todas las semillas):" % T_BASE)
    for w in OMEGAS_EXTRA:
        res = [solve_sor_kagome(vecinos, J=J, T=T_BASE, omega=w, tol=TOL,
                                max_iter=MAX_ITER, seed=s)[1:] for s in SEMILLAS]
        n_ok = sum(ok for _, ok in res)
        ks_ok = [k for k, ok in res if ok]
        mk = np.mean(ks_ok) if ks_ok else float("nan")
        reportar(f"       omega = {w}: convergieron {n_ok}/{len(SEMILLAS)}; "
                 f"media de iteraciones (convergidas) = {mk:.1f}")

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for s in SEMILLAS:
        ys = [iters[(w, s)][0] for w in OMEGAS]
        ax.plot(OMEGAS, ys, "-o", ms=4, lw=1.1, alpha=0.55,
                color=AZUL if s == 42 else GRIS,
                label="semilla 42 (codigo base)" if s == 42 else
                ("otras semillas" if s == SEMILLAS[1] else None))
    media = [np.mean([iters[(w, s)][0] for s in SEMILLAS]) for w in OMEGAS]
    ax.plot(OMEGAS, media, "-s", color=NARANJA, lw=2.0, ms=5, label="media")
    ax.axvline(omega_opt, color="#191919", ls="--", lw=1.0)
    ax.text(omega_opt + 0.02, ax.get_ylim()[1] * 0.92,
            rf"$\omega_{{opt}}={omega_opt}$", fontsize=9)
    ax.axhline(MAX_ITER, color=GRIS, ls=":", lw=1.0)
    ax.text(OMEGAS[0], MAX_ITER * 1.02, "max_iter (sin convergencia)",
            color=GRIS, fontsize=8)
    ax.set_xlabel(r"parametro de sobrerelajacion $\omega$")
    ax.set_ylabel("iteraciones hasta converger")
    ax.set_title(rf"C1. Iteraciones vs $\omega$  ($T={T_BASE}$, $H_{{ext}}=0$)")
    ax.legend(fontsize=8)
    guardar(fig, "fig_omega.png")

    # ---------------- C2: verificacion del estado magnetico ---------------
    m0, k0, ok0 = solve_sor_kagome(vecinos, J=J, T=T_BASE, omega=omega_opt,
                                   tol=TOL, max_iter=MAX_ITER, seed=42)
    M0 = magnetizacion_neta(m0)
    mb0 = magnetizacion_local(m0)
    ab, bc, ca = angulos_en_celdas(m0, L)
    at, st, rel = angulos_en_triangulos(m0, triangulos)
    gAB, gBC, gCA, normas = angulo_subredes_promedio(m0, sub)
    reportar(f"\n[C2] Estado a T = {T_BASE}, omega = {omega_opt}, seed = 42 "
             f"(iteraciones: {k0}, convergio: {ok0})")
    reportar(f"     Magnetizacion neta M = ({M0[0]:+.2e}, {M0[1]:+.2e}), "
             f"|M| = {np.linalg.norm(M0):.2e}")
    reportar(f"     Magnetizacion local m_barra = {mb0:.6f}   "
             f"(valor autoconsistente teorico m = L(2Jm/T): {m_autoconsistente(T_BASE):.6f})")
    reportar(f"     Angulos entre subredes de la misma celda: AB = {ab:.2f}, "
             f"BC = {bc:.2f}, CA = {ca:.2f} grados")
    reportar(f"     Angulo medio entre espines de un mismo triangulo (todos los "
             f"triangulos): {at:.3f} +- {st:.3f} grados")
    reportar(f"     |suma de los 3 espines de un triangulo| / m_barra = {rel:.2e}")
    reportar(f"     Vector promedio de cada subred (sobre toda la red): |m_A| = "
             f"{normas[0]:.3f}, |m_B| = {normas[1]:.3f}, |m_C| = {normas[2]:.3f}")
    reportar(f"     Angulos entre los promedios de subred: AB = {gAB:.1f}, "
             f"BC = {gBC:.1f}, CA = {gCA:.1f} grados")

    # Estados de varias semillas: son todos de 120 grados por triangulo?
    reportar("     Revision con varias semillas (omega_opt):")
    estados = {}
    for s in SEMILLAS:
        ms, ks, oks = solve_sor_kagome(vecinos, J=J, T=T_BASE, omega=omega_opt,
                                       tol=TOL, max_iter=MAX_ITER, seed=s)
        estados[s] = ms
        a_c = angulos_en_celdas(ms, L)
        a_t, s_t, r_t = angulos_en_triangulos(ms, triangulos)
        _, _, _, nrm = angulo_subredes_promedio(ms, sub)
        reportar(f"       seed {s:5d}: it={ks:5d} |M|={np.linalg.norm(magnetizacion_neta(ms)):.1e}"
                 f"  m_barra={magnetizacion_local(ms):.4f}  angulo celda={np.mean(a_c):6.2f}"
                 f"  angulo triangulo={a_t:7.3f} +- {s_t:5.2f}  |suma tri|/m={r_t:.3f}"
                 f"  |mean subred A|={nrm[0]:.3f}")
    reportar(f"     (valor ideal de los estados de 120 grados: m = {m_autoconsistente(T_BASE):.4f}, "
             f"dispersion angular 0, |suma tri| = 0)")

    # Estado "ideal": arranque en la estructura q=0 (A: 0, B: 120, C: 240 grados) + ruido
    ang_q0 = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])[sub]
    rng = np.random.RandomState(0)
    m_q0 = 0.5 * np.column_stack((np.cos(ang_q0), np.sin(ang_q0))) + 0.05 * rng.randn(N, 2)
    mq, kq, okq = solve_sor_kagome(vecinos, J=J, T=T_BASE, omega=omega_opt, tol=TOL,
                                   max_iter=MAX_ITER, m_inicial=m_q0)
    a_cq = angulos_en_celdas(mq, L)
    a_tq, s_tq, r_tq = angulos_en_triangulos(mq, triangulos)
    gABq, gBCq, gCAq, nrmq = angulo_subredes_promedio(mq, sub)
    reportar(f"     Arranque ordenado (q=0 + ruido): it={kq}, conv={okq}, "
             f"|M|={np.linalg.norm(magnetizacion_neta(mq)):.1e}, m_barra={magnetizacion_local(mq):.6f}, "
             f"angulos de celda=({a_cq[0]:.3f}, {a_cq[1]:.3f}, {a_cq[2]:.3f}), "
             f"angulo triangulo={a_tq:.4f} +- {s_tq:.4f}, |suma tri|/m={r_tq:.1e}, "
             f"|mean subred A|={nrmq[0]:.4f}")

    # Estado con campo para comparar (se usa tambien en C4)
    mH, kH, okH = solve_sor_kagome(vecinos, J=J, T=T_BASE, H_ext=H_CAMPO,
                                   omega=omega_opt, tol=TOL, max_iter=MAX_ITER_T, seed=42)

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.2))
    figura_quiver(axs[0], pos, m0, sub, vecinos, L, a1, a2,
                  rf"$H_{{ext}}=0$, $T={T_BASE}$")
    figura_quiver(axs[1], pos, mH, sub, vecinos, L, a1, a2,
                  rf"$H_{{ext}}=(0.2,\,0)$, $T={T_BASE}$")
    handles, etiquetas = axs[0].get_legend_handles_labels()
    fig.legend(handles, etiquetas, loc="lower center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("C2. Mapa vectorial de los espines en el plano (111)", fontsize=11)
    guardar(fig, "fig_quiver.png")

    # ---------------- C3: m_barra(T) --------------------------------------
    T_gruesa = list(np.round(np.arange(0.1, 2.51, 0.1), 3))
    T_fina = list(np.round(np.arange(0.50, 0.801, 0.025), 3))
    T_lista = sorted(set(T_gruesa + T_fina))
    reportar(f"\n[C3] Barrido en temperatura con omega = {omega_opt}, H_ext = 0, "
             f"max_iter = {MAX_ITER_T}")
    reportar("     (si omega_opt no converge a una T, se reintenta con omega = 1.0 y luego 0.6)")
    reportar("      T      m_barra   m_teorico   |M|        max|m|   iter   omega   conv")
    datos_T = []
    for T in T_lista:
        mT, kT, okT, wT = sor_con_respaldo(vecinos, omega_opt, J=J, T=T, tol=TOL,
                                           max_iter=MAX_ITER_T, seed=42)
        mb = magnetizacion_local(mT)
        Mn = np.linalg.norm(magnetizacion_neta(mT))
        mmax = np.linalg.norm(mT, axis=1).max()
        datos_T.append((T, mb, Mn, kT, okT, wT))
        reportar(f"     {T:5.3f}   {mb:8.5f}  {m_autoconsistente(T):8.5f}   "
                 f"{Mn:8.1e}  {mmax:6.3f}  {kT:6d}  {wT:5.2f}   {'si' if okT else 'NO'}")
    Ts = np.array([d[0] for d in datos_T])
    mbs = np.array([d[1] for d in datos_T])
    ws_T = np.array([d[5] for d in datos_T])

    # Estimacion de T_N: (a) umbral y (b) ajuste lineal de m^2 vs T cerca de la transicion
    sel_umbral = np.where(mbs < 0.05)[0]
    TN_umbral = Ts[sel_umbral[0]] if len(sel_umbral) else np.nan
    sel_fit = (mbs > 0.15) & (mbs < 0.45)
    pend, inter = np.polyfit(Ts[sel_fit], mbs[sel_fit] ** 2, 1)
    TN_fit = -inter / pend
    TN_teo = 2.0 * J / 3.0
    reportar(f"     T_N estimada (primer T con m_barra < 0.05): {TN_umbral:.3f}")
    reportar(f"     T_N estimada (ajuste lineal de m^2 vs T, {sel_fit.sum()} puntos): "
             f"{TN_fit:.4f}")
    reportar(f"     T_N de campo medio analitica 2J/3 = {TN_teo:.4f}")

    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    Tt = np.linspace(0.05, 2.5, 600)
    ax.plot(Tt, [m_autoconsistente(t) for t in Tt], color=NARANJA, lw=1.8,
            label=r"teoria: $m=L(2Jm/T)$")
    mk_ = ws_T == omega_opt
    ax.plot(Ts[mk_], mbs[mk_], "o", color=AZUL, ms=4.5, label=rf"SOR, $\omega={omega_opt}$")
    if (~mk_).any():
        ax.plot(Ts[~mk_], mbs[~mk_], "o", mfc="white", color=AZUL, ms=5,
                label=r"SOR, $\omega$ de respaldo")
    ax.plot(Ts, [d[2] for d in datos_T], "s", color=AQUA, ms=3.5,
            label=r"$|\mathbf{M}|$ (magnetizacion neta)")
    ax.axvline(TN_teo, color="#191919", ls="--", lw=1.0)
    ax.text(TN_teo + 0.03, 0.78, r"$T_N^{MF}=2J/3$", fontsize=9)
    ax.set_xlabel(r"$T$ (unidades de $J/k_B$)")
    ax.set_ylabel(r"$\bar m$")
    ax.set_title(rf"C3. Magnetizacion local vs temperatura ($\omega={omega_opt}$)")
    ax.legend(fontsize=8)
    guardar(fig, "fig_mT.png")

    # ---------------- C4: respuesta a campo externo ------------------------
    MH = magnetizacion_neta(mH)
    chi_T0 = 1.0 / (6.0 * J)
    reportar(f"\n[C4] Campo externo H_ext = (0.2, 0) a T = {T_BASE}, omega = {omega_opt}")
    reportar(f"     Sin campo: M = ({M0[0]:+.3e}, {M0[1]:+.3e})")
    reportar(f"     Con campo: M = ({MH[0]:+.5f}, {MH[1]:+.5f}),  iter = {kH}, "
             f"conv = {okH}")
    reportar(f"     Susceptibilidad chi = M_x/H_x = {MH[0] / H_CAMPO[0]:.4f}   "
             f"(limite T->0 clasico: 1/(6J) = {chi_T0:.4f})")
    atH, stH, relH = angulos_en_triangulos(mH, triangulos)
    reportar(f"     Con campo: m_barra = {magnetizacion_local(mH):.5f}, "
             f"angulo medio entre espines de un triangulo = {atH:.2f} +- {stH:.2f} grados")

    T_chi = [0.1, 0.3, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5]
    reportar("     Susceptibilidad vs T (campo H = 0.2):")
    reportar("     chi_orden: mismo calculo pero arrancando desde la estructura q=0 (T < T_N)")
    reportar("        T     M_x       chi=M_x/H   chi_teoria(T>T_N)  chi_orden   iter  omega  conv")
    chis = []
    for T in T_chi:
        mc, kc, okc, wc = sor_con_respaldo(vecinos, omega_opt, J=J, T=T, H_ext=H_CAMPO,
                                           tol=TOL, max_iter=MAX_ITER_T, seed=42)
        Mc = magnetizacion_neta(mc)
        chi = Mc[0] / H_CAMPO[0]
        teo = 1.0 / (3.0 * T + 4.0 * J) if T > TN_teo else float("nan")
        if T < TN_teo:     # arranque ordenado (q=0 con |m| teorico y algo de ruido)
            mi = m_autoconsistente(T) * np.column_stack((np.cos(ang_q0), np.sin(ang_q0))) \
                + 0.02 * np.random.RandomState(0).randn(N, 2)
            mo, ko, oko, wo = sor_con_respaldo(vecinos, omega_opt, J=J, T=T, H_ext=H_CAMPO,
                                               tol=TOL, max_iter=MAX_ITER_T, m_inicial=mi)
            chi_o = magnetizacion_neta(mo)[0] / H_CAMPO[0]
        else:
            chi_o = chi
        chis.append((T, Mc[0], chi, teo, kc, okc, chi_o))
        teo_txt = f"{teo:8.4f}" if T > TN_teo else "   -    "
        reportar(f"       {T:4.2f}  {Mc[0]:8.5f}  {chi:8.4f}    {teo_txt}"
                 f"            {chi_o:8.4f}   {kc:5d}  {wc:4.2f}   {'si' if okc else 'NO'}")

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    cT = np.array([c[0] for c in chis]); cchi = np.array([c[2] for c in chis])
    cchi_o = np.array([c[6] for c in chis])
    ax.plot(cT, cchi, "o-", color=AZUL, ms=5, lw=1.3,
            label=r"SOR, arranque aleatorio ($H_{ext}=0.2$)")
    ax.plot(cT, cchi_o, "D", mfc="white", color=AZUL, ms=6,
            label="SOR, arranque ordenado (q=0)")
    Tp = np.linspace(TN_teo, 2.5, 200)
    ax.plot(Tp, 1.0 / (3.0 * Tp + 4.0 * J), color=NARANJA, lw=1.6,
            label=r"paramagnetico: $\chi=1/(3T+4J)$")
    ax.axhline(chi_T0, color=AQUA, lw=1.4, ls="-.", label=r"$T\to0$: $\chi=1/(6J)$")
    ax.axvline(TN_teo, color="#191919", ls="--", lw=1.0)
    ax.set_xlabel(r"$T$ (unidades de $J/k_B$)")
    ax.set_ylabel(r"$\chi = M_x/H_x$")
    ax.set_title("C4. Respuesta a un campo externo en la direccion x")
    ax.legend(fontsize=8)
    guardar(fig, "fig_campo.png")

    # ---------------- C5: analisis lineal (radio espectral de SOR) --------
    Ady = np.zeros((N, N))
    for i in range(N):
        for j in vecinos[i]:
            Ady[i, j] = 1.0
    ev = np.linalg.eigvalsh(Ady)
    reportar(f"\n[C5] Matriz de adyacencia de la supercelda: lambda_min = {ev[0]:.4f}, "
             f"lambda_max = {ev[-1]:.4f}")
    reportar(f"     Multiplicidad de lambda = -2 (banda plana): "
             f"{int(np.sum(np.abs(ev + 2.0) < 1e-8))} de {N} modos")
    reportar(f"     T_N de campo medio = -lambda_min * J / 3 = {-ev[0] * J / 3.0:.4f}")

    Lw = np.tril(Ady, -1)
    Up = np.triu(Ady, 1)
    I = np.eye(N)
    om_fino = np.arange(0.05, 1.96, 0.05)

    def radio_espectral(w, T):
        kap = J / (3.0 * T)
        Tw = np.linalg.solve(I + w * kap * Lw, (1.0 - w) * I - w * kap * Up)
        return np.max(np.abs(np.linalg.eigvals(Tw)))

    T_lin = [0.70, 0.80, 1.0, 1.5, 2.5]
    reportar("     Iteracion lineal (fase paramagnetica, T > T_N): omega_opt lineal")
    reportar("        T      omega_opt   rho_SOR    rho_GS(w=1)  rho_Jacobi   iter. SOR estimadas (reducir 1e-6)")
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    colores_lin = [AZUL, NARANJA, AQUA, "#f2a600", "#6a4ce2"]
    omega_lin = {}
    for T, col in zip(T_lin, colores_lin):
        rhos = np.array([radio_espectral(w, T) for w in om_fino])
        k_min = int(np.argmin(rhos))
        omega_lin[T] = om_fino[k_min]
        n_est = np.log(1e-6) / np.log(rhos[k_min])
        rho_gs = radio_espectral(1.0, T)
        rho_j = np.max(np.abs((J / (3.0 * T)) * ev))
        reportar(f"       {T:5.2f}    {om_fino[k_min]:5.2f}      {rhos[k_min]:.4f}     "
                 f"{rho_gs:.4f}       {rho_j:.4f}      {n_est:8.1f}")
        ax.plot(om_fino, rhos, color=col, lw=1.6, label=f"$T={T}$")
        ax.plot(om_fino[k_min], rhos[k_min], "o", color=col, ms=5)
    ax.axhline(1.0, color=GRIS, ls=":", lw=1.0)
    ax.set_xlabel(r"$\omega$"); ax.set_ylabel(r"radio espectral $\rho(\mathcal{T}_\omega)$")
    ax.set_title(r"C5. Radio espectral de SOR lineal ($T>T_N$): $\rho<1$ si $0<\omega<2$")
    ax.set_ylim(0.0, 1.05); ax.legend(fontsize=8, ncol=2)
    guardar(fig, "fig_rho_lineal.png")

    # ---------------- C6: omega optimo vs T (nolineal) --------------------
    T_scan = [0.3, 0.5, 0.6, 0.65, 0.7, 0.8, 1.0, 1.5]
    om_scan = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 1.9]
    MAX_ITER_S = 20000
    reportar(f"\n[C6] omega optimo vs T (iteraciones, semilla 42, max_iter = {MAX_ITER_S})")
    reportar("        T  | " + " ".join(f"w={w:<5}" for w in om_scan) + "| omega_opt")
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    colores_s = [AZUL, NARANJA, AQUA, "#f2a600", "#6a4ce2", "#ee7fac", "#008a17", "#ec4647"]
    for T, col in zip(T_scan, colores_s):
        its, oks = [], []
        for w in om_scan:
            _, kk, okk = solve_sor_kagome(vecinos, J=J, T=T, omega=w, tol=TOL,
                                          max_iter=MAX_ITER_S, seed=42)
            its.append(kk); oks.append(okk)
        cand = [(kk, w) for kk, w, okk in zip(its, om_scan, oks) if okk]
        w_opt_T = min(cand)[1] if cand else float("nan")
        fila = " ".join((f"{kk:<7d}" if okk else f"{kk:<4d}(X)")
                        for kk, okk in zip(its, oks))
        reportar(f"      {T:4.2f} | {fila}| {w_opt_T}")
        ax.plot(om_scan, its, "-o", ms=4, lw=1.4, color=col, label=f"$T={T}$")
        for w, kk, okk in zip(om_scan, its, oks):
            if not okk:
                ax.plot(w, kk, "x", color="#191919", ms=7)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\omega$"); ax.set_ylabel("iteraciones (escala log)")
    ax.set_title(r"C6. Iteraciones vs $\omega$ a distintas $T$ ($\times$: no convergio)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    guardar(fig, "fig_omega_vs_T.png")

    # ---------------- C7: Jacobi vs Gauss-Seidel vs SOR --------------------
    T_cmp = [0.5, 0.8, 1.0, 1.5, 2.0]
    reportar(f"\n[C7] Jacobi vs Gauss-Seidel vs SOR (iteraciones, semilla 42, "
             f"max_iter = {MAX_ITER_T}; X = no convergio)")
    reportar("        T  |  Jacobi   Gauss-Seidel(w=1)   SOR(w=1.2)   SOR(w=1.8)")
    for T in T_cmp:
        res = []
        _, kj, okj = jacobi_kagome(vecinos, J=J, T=T, tol=TOL, max_iter=MAX_ITER_T)
        res.append((kj, okj))
        for w in (1.0, 1.2, 1.8):
            _, kk, okk = solve_sor_kagome(vecinos, J=J, T=T, omega=w, tol=TOL,
                                          max_iter=MAX_ITER_T, seed=42)
            res.append((kk, okk))
        txt = "   ".join((f"{kk:<9d}" if okk else f"{kk:<5d}(X)  ") for kk, okk in res)
        reportar(f"      {T:4.2f} |  {txt}")

    reportar(f"\nTiempo total de calculo: {time.time() - t_inicio:.1f} s")
    ruta = CARPETA_SALIDA / "resumen_resultados.txt"
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(LINEAS_RESUMEN) + "\n")
    print(f"\nFiguras y resumen guardados en: {CARPETA_SALIDA.name}/")
    if MOSTRAR_FIGURAS:
        plt.show()


if __name__ == "__main__":
    main()
