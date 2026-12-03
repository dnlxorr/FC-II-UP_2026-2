#Magnetizacion del Mn3NiN (111) con SOR: red de kagome en campo medio
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

np.seterr(over="ignore", invalid="ignore")   #omega >= 2 puede desbordar

#Carpetas de salida (junto a este archivo)
AQUI = Path(__file__).resolve().parent
FIG = AQUI / "figuras"
FIG.mkdir(exist_ok=True)
archivo = open(AQUI / "resultados.txt", "w", encoding="utf-8")

#Imprime y guarda en resultados.txt
def anotar(texto=""):
    print(texto)
    archivo.write(texto + "\n")

#Parametros del taller
L = 6
J = 1.0
T0 = 0.5
TOL = 1e-6
OMEGAS = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]
SEMILLAS = list(range(1, 11))          #10 arranques aleatorios extra
HCAMPO = np.array([0.2, 0.0])
TN = 2*J/3                             #T de Neel de campo medio (teoria)

#Estilo de las graficas
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight"})
COL = ["#D85A30", "#1D9E75", "#7F77DD"]    #subredes A, B, C
AZUL, GRIS, NAR, OSC = "#185FA5", "#888780", "#D85A30", "#444441"


# ================= PARTE A: red de kagome =================
a1 = np.array([1.0, 0.0])
a2 = np.array([0.5, np.sqrt(3)/2])
base = [np.zeros(2), a1/2, a2/2]       #A, B, C
N = 3*L*L

#Indice de un sitio (frontera periodica con %)
def indice(n1, n2, s):
    return 3*((n1 % L)*L + (n2 % L)) + s

#Vecinos de cada subred: (cambio en n1, cambio en n2, subred)
REGLAS = {0: [(0, 0, 1), (-1, 0, 1), (0, 0, 2), (0, -1, 2)],
          1: [(0, 0, 0), (1, 0, 0), (0, 0, 2), (1, -1, 2)],
          2: [(0, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 1, 1)]}

pos = np.zeros((N, 2))
sub = np.zeros(N, dtype=int)
for n1 in range(L):
    for n2 in range(L):
        for s in range(3):
            i = indice(n1, n2, s)
            pos[i] = n1*a1 + n2*a2 + base[s]
            sub[i] = s
vecinos = np.zeros((N, 4), dtype=int)
for i in range(N):
    n1, n2, s = (i//3)//L, (i//3) % L, sub[i]
    vecinos[i] = [indice(n1+d1, n2+d2, t) for d1, d2, t in REGLAS[s]]

#Triangulos: hacia arriba (misma celda) y hacia abajo
tri = []
for n1 in range(L):
    for n2 in range(L):
        tri.append([indice(n1, n2, 0), indice(n1, n2, 1), indice(n1, n2, 2)])
        tri.append([indice(n1, n2, 0), indice(n1-1, n2, 1), indice(n1, n2-1, 2)])
tri = np.array(tri)

#Distancia usando la copia periodica mas cercana
def dist_periodica(p, q):
    d = q - p
    return min(np.linalg.norm(d + u*L*a1 + v*L*a2) for u in (-1, 0, 1) for v in (-1, 0, 1))

#Comprobaciones de la red
for i in range(N):
    assert len(set(vecinos[i])) == 4
    for j in vecinos[i]:
        assert abs(dist_periodica(pos[i], pos[j]) - 0.5) < 1e-12
        assert i in vecinos[j]
for t in tri:
    assert t[1] in vecinos[t[0]] and t[2] in vecinos[t[0]] and t[2] in vecinos[t[1]]
anotar("PARTE A")
anotar(f"  N = {N} sitios, {len(tri)} triangulos, {N*4//2} enlaces; distancias 1/2 y simetria OK")

#Espectro de la matriz de vecinos (dato extra)
A = np.zeros((N, N))
for i in range(N):
    A[i, vecinos[i]] = 1
ev = np.linalg.eigvalsh(A)
anotar(f"  autovalores de vecindad: min = {ev[0]:.4f}, max = {ev[-1]:.4f}, "
       f"veces que aparece -2 = {int(np.sum(abs(ev+2) < 1e-8))}")

#Figura de la red
fig, ax = plt.subplots(figsize=(4.2, 3.6))
for i in range(N):
    for j in vecinos[i]:
        if j > i and np.linalg.norm(pos[j]-pos[i]) < 0.55:
            ax.plot(*zip(pos[i], pos[j]), color="#B4B2A9", lw=0.7, zorder=1)
for s, nom in enumerate("ABC"):
    ax.scatter(*pos[sub == s].T, s=16, color=COL[s], zorder=3, label=f"subred {nom}")
celda = np.array([[0, 0], a1, a1+a2, a2, [0, 0]])
ax.plot(celda[:, 0], celda[:, 1], "--", color=OSC, lw=1, label="celda unitaria")
ax.annotate("", xy=a1, xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1.2, color=OSC))
ax.annotate("", xy=a2, xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1.2, color=OSC))
ax.text(0.45, -0.28, r"$\mathbf{a}_1$", fontsize=9)
ax.text(-0.15, 0.55, r"$\mathbf{a}_2$", fontsize=9)
ax.set_aspect("equal")
ax.axis("off")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, handlelength=1.2, columnspacing=1.0)
fig.savefig(FIG / "fig1_red_kagome.png")
plt.close(fig)


# ================= PARTE B: metodo SOR =================
#Funcion de Langevin
def langevin(x):
    if x < 1e-6:
        return x / 3.0
    return (1.0 / np.tanh(x)) - (1.0 / x)

#Langevin para un arreglo (para Jacobi)
def langevin_vec(x):
    xs = np.maximum(x, 1e-6)
    return np.where(x < 1e-6, x/3.0, 1.0/np.tanh(xs) - 1.0/xs)

#SOR: codigo base del taller (m0 opcional; si es None, arranque de la semilla 42)
def solve_sor_kagome(neighbors, J=1.0, T=0.5, H_ext=np.array([0.0, 0.0]),
                     omega=1.2, tol=1e-6, max_iter=5000, m0=None):
    N = len(neighbors)
    if m0 is None:
        np.random.seed(42)
        angles = np.random.uniform(0, 2*np.pi, N)
        m = np.column_stack((np.cos(angles), np.sin(angles))) * 0.5
    else:
        m = m0.copy()
    for k in range(1, max_iter + 1):
        max_diff = 0.0
        for i in range(N):
            sum_nn = np.sum(m[neighbors[i]], axis=0)          #vecinos mas recientes
            H_eff = -J * sum_nn + H_ext                       #campo efectivo
            H_norm = np.linalg.norm(H_eff)
            if H_norm > 1e-12:
                m_gs = langevin(H_norm / T) * (H_eff / H_norm)    #paso Gauss-Seidel
            else:
                m_gs = np.zeros(2)
            m_new = (1.0 - omega) * m[i] + omega * m_gs       #paso SOR
            diff = np.linalg.norm(m_new - m[i])
            if diff > max_diff:
                max_diff = diff
            m[i] = m_new
        if not np.isfinite(max_diff):                         #se disparo
            return m, k, False
        if max_diff < tol:
            return m, k, True
    return m, max_iter, False

#Jacobi: todos los sitios se actualizan con los valores viejos
def jacobi(m0, J=1.0, T=0.5, H_ext=np.array([0.0, 0.0]), omega=1.0, tol=1e-6, max_iter=5000):
    m = m0.copy()
    for k in range(1, max_iter + 1):
        H_eff = -J*m[vecinos].sum(axis=1) + H_ext
        h = np.linalg.norm(H_eff, axis=1)
        m_gs = (langevin_vec(h/T)/np.maximum(h, 1e-12))[:, None]*H_eff
        m_new = (1 - omega)*m + omega*m_gs
        diff = np.max(np.linalg.norm(m_new - m, axis=1))
        m = m_new
        if not np.isfinite(diff):
            return m, k, False
        if diff < tol:
            return m, k, True
    return m, max_iter, False

#Arranque aleatorio (semilla 42 = el del taller)
def arranque_azar(semilla):
    rng = np.random.RandomState(semilla)
    th = rng.uniform(0, 2*np.pi, N)
    return 0.5*np.column_stack((np.cos(th), np.sin(th)))

#Arranque ordenado: A 90, B 210, C 330 grados, con ruido
def arranque_120(ruido=0.1):
    rng = np.random.default_rng(1)
    th = np.radians([90, 210, 330])[sub] + ruido*rng.standard_normal(N)
    return 0.5*np.column_stack((np.cos(th), np.sin(th)))


# ================= Observables =================
#Angulo entre dos vectores (grados)
def angulo(u, v):
    c = np.dot(u, v)/(np.linalg.norm(u)*np.linalg.norm(v))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))

#Resumen de un estado
def observables(m):
    mod = np.linalg.norm(m, axis=1)
    M = m.mean(axis=0)
    sumas = np.linalg.norm(m[tri].sum(axis=1), axis=1)
    angs = [angulo(m[t[a]], m[t[b]]) for t in tri for a, b in [(0, 1), (1, 2), (2, 0)]]
    mA, mB, mC = [m[sub == s].mean(axis=0) for s in range(3)]
    return dict(M=M, absM=np.linalg.norm(M), mbar=mod.mean(), mmin=mod.min(), mmax=mod.max(),
                suma_max=sumas.max(), ang_med=np.mean(angs), ang_std=np.std(angs),
                AB=angulo(mA, mB), BC=angulo(mB, mC), CA=angulo(mC, mA),
                largo_sub=np.linalg.norm(mA))

#Inversa de Langevin (biseccion)
def inv_langevin(y):
    if y < 1e-9:
        return 0.0
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = 0.5*(lo + hi)
        if langevin(mid) < y:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)

#Energia libre de campo medio por sitio
def energia_libre(m, T, H_ext=np.zeros(2)):
    E = 0.5*J*np.sum(m*m[vecinos].sum(axis=1)) - np.dot(H_ext, m.sum(axis=0))
    S = 0.0
    for y in np.linalg.norm(m, axis=1):
        x = inv_langevin(y)
        if x > 1e-6:
            S += x*y - (x + np.log1p(-np.exp(-2*x)) - np.log(2*x))   #x*y - ln(sinh x / x)
    return (E + T*S)/N

#Solucion de m = L(2Jm/T) (biseccion)
def m_teorica(T):
    if T >= TN:
        return 0.0
    lo, hi = 1e-9, 1.0
    for _ in range(200):
        mid = 0.5*(lo + hi)
        if langevin(2*J*mid/T) > mid:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


# ================= Ejemplo de juguete: x = cos x =================
anotar("\nEJEMPLO x = cos x (x0 = 1)")
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for w, c, mk in [(0.6, AZUL, "s"), (1.0, GRIS, "o"), (1.4, NAR, "^")]:
    x, xs = 1.0, [1.0]
    for _ in range(12):
        x = (1 - w)*x + w*np.cos(x)
        xs.append(x)
    anotar(f"  omega={w}: " + " ".join(f"{v:.4f}" for v in xs))
    ax.plot(range(13), xs, "-"+mk, color=c, ms=3.5, lw=1, label=f"$\\omega={w}$")
ax.axhline(0.7391, color=OSC, lw=0.8, ls=":")
ax.set_xlabel("iteración $k$")
ax.set_ylabel("$x_k$")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
fig.savefig(FIG / "fig2_coseno.png")
plt.close(fig)


# ================= C1: optimizar omega =================
anotar("\nC1: iteraciones a T = 0.5, H = 0, tol = 1e-6, max_iter = 5000")
anotar("  omega | semilla42 | media 10 semillas (min-max) | convergen | arranque 120")
c1 = []
for w in OMEGAS + [1.9, 1.95, 2.0]:
    _, k42, ok42 = solve_sor_kagome(vecinos, T=T0, omega=w)
    _, kor, okor = solve_sor_kagome(vecinos, T=T0, omega=w, m0=arranque_120())
    if w <= 1.8:
        ks = [solve_sor_kagome(vecinos, T=T0, omega=w, m0=arranque_azar(s))[1:] for s in SEMILLAS]
        kok = [k for k, ok in ks if ok]
        media, kmin, kmax, nok = np.mean(kok), min(kok), max(kok), len(kok)
    else:
        media = kmin = kmax = np.nan
        nok = -1
    c1.append((w, k42, ok42, media, kmin, kmax, nok, kor, okor))
    txt_azar = f"{media:7.1f} ({kmin}-{kmax})" if nok > 0 else "   (no se corrio)"
    anotar(f"  {w:4.2f}  | {k42:5d} {'si' if ok42 else 'NO'} | {txt_azar:22s} | "
           f"{nok if nok >= 0 else '-':>2}/10 | {kor:5d} {'si' if okor else 'NO'}")
c1a = [f for f in c1 if f[0] <= 1.8]
W_OPT = c1a[int(np.argmin([f[7] for f in c1a]))][0]
anotar(f"  omega optimo (arranque ordenado) = {W_OPT}")
anotar(f"  omega con menor media (arranque aleatorio) = {c1a[int(np.argmin([f[3] for f in c1a]))][0]}")

fig, ax = plt.subplots(figsize=(3.6, 2.7))
ws = [f[0] for f in c1a]
ax.fill_between(ws, [f[4] for f in c1a], [f[5] for f in c1a], color=NAR, alpha=0.15, lw=0)
ax.plot(ws, [f[3] for f in c1a], "^--", color=NAR, ms=4, label="aleatorio: media de 10 (banda: mín–máx)")
ax.plot(ws, [f[1] for f in c1a], "o-", color=GRIS, ms=4, label="aleatorio: semilla 42")
ax.plot(ws, [f[7] for f in c1a], "s-", color=AZUL, ms=4, label="arranque cerca de 120°")
ax.set_yscale("log")
ax.set_ylim(20, 2e4)
ax.set_yticks([30, 100, 300, 1000, 3000])
ax.set_yticklabels(["30", "100", "300", "1k", "3k"])
ax.minorticks_off()
ax.set_xlabel(r"$\omega$")
ax.set_ylabel("iteraciones hasta converger")
ax.legend(loc="upper right")
fig.savefig(FIG / "fig3_omega.png")
plt.close(fig)


# ================= C2: estado magnetico =================
anotar(f"\nC2: estado a T = {T0}, omega = {W_OPT}, H = 0")
m_az, k_az, _ = solve_sor_kagome(vecinos, T=T0, omega=W_OPT)
m_or, k_or, _ = solve_sor_kagome(vecinos, T=T0, omega=W_OPT, m0=arranque_120())
for nombre, m, k in [("aleatorio (semilla 42)", m_az, k_az), ("ordenado", m_or, k_or)]:
    o = observables(m)
    anotar(f"  {nombre}: iter={k}, |M|={o['absM']:.2e}, mbar={o['mbar']:.6f}, "
           f"|m| en [{o['mmin']:.4f}, {o['mmax']:.4f}]")
    anotar(f"     subredes AB/BC/CA = {o['AB']:.2f} / {o['BC']:.2f} / {o['CA']:.2f}; "
           f"largo del promedio de A = {o['largo_sub']:.4f}")
    anotar(f"     angulos en triangulos = {o['ang_med']:.3f} +- {o['ang_std']:.3f}; "
           f"peor |suma de triangulo| = {o['suma_max']:.2e}; F = {energia_libre(m, T0):.5f}")
anotar(f"  teoria: m = {m_teorica(T0):.6f}")
anotar("  las 10 semillas extra (omega optimo):")
F_az = []
for s in SEMILLAS:
    ms, ks, _ = solve_sor_kagome(vecinos, T=T0, omega=W_OPT, m0=arranque_azar(s))
    o = observables(ms)
    F_az.append(energia_libre(ms, T0))
    anotar(f"     semilla {s:2d}: iter={ks:4d}, mbar={o['mbar']:.4f}, "
           f"peor suma={o['suma_max']:.3f}, F={F_az[-1]:.5f}")
anotar(f"  F aleatorios en [{min(F_az):.5f}, {max(F_az):.5f}]; F ordenado = {energia_libre(m_or, T0):.5f}")

#Mapa de espines
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
for ax, m, letra, tit in [(axs[0], m_az, "a", "Arranque aleatorio"),
                          (axs[1], m_or, "b", "Arranque ordenado")]:
    for t in tri[0::2]:
        ax.fill(*pos[t].T, color="#F1EFE8", zorder=0)
    for s in range(3):
        sel = sub == s
        ax.quiver(pos[sel, 0], pos[sel, 1], m[sel, 0], m[sel, 1], color=COL[s],
                  angles="xy", scale_units="xy", scale=1.4, pivot="middle", width=0.008)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(tit, fontsize=9)
    ax.text(-0.02, 1.04, letra, transform=ax.transAxes, fontsize=11, fontweight="bold")
for s, nom in enumerate("ABC"):
    axs[1].plot([], [], "s", color=COL[s], label=f"subred {nom}")
fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
fig.savefig(FIG / "fig4_espines.png")
plt.close(fig)

#Histograma de |m_i|
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.hist(np.linalg.norm(m_az, axis=1), bins=np.linspace(0.25, 0.72, 25), color=GRIS, label="aleatorio")
ax.axvline(m_teorica(T0), color=AZUL, lw=1.5, label="ordenado (todos)")
ax.set_xlabel(r"$|\mathbf{m}_i|$")
ax.set_ylabel("número de sitios")
ax.legend(loc="upper left")
fig.savefig(FIG / "fig5_histograma.png")
plt.close(fig)


# ================= C3: m vs T =================
anotar(f"\nC3: barrido en T con omega = {W_OPT}, max_iter = 20000")
anotar("     T    mbar_ord   mbar_azar   m_teo    |M|_azar   it_ord  it_azar")
Ts = sorted(set(np.round(np.arange(0.1, 2.501, 0.05), 3)) | set(np.round(np.arange(0.60, 0.665, 0.01), 3)))
c3 = []
for T in Ts:
    mo, ko, oko = solve_sor_kagome(vecinos, T=T, omega=W_OPT, m0=arranque_120(), max_iter=20000)
    ma, ka, oka = solve_sor_kagome(vecinos, T=T, omega=W_OPT, max_iter=20000)
    fila = (T, observables(mo)["mbar"], observables(ma)["mbar"], m_teorica(T),
            observables(ma)["absM"], ko, oko, ka, oka)
    c3.append(fila)
    anotar(f"   {T:5.2f}  {fila[1]:.5f}   {fila[2]:.5f}   {fila[3]:.5f}   {fila[4]:.1e}  "
           f"{ko:6d}{'' if oko else '(X)'} {ka:6d}{'' if oka else '(X)'}")
c3 = np.array(c3, dtype=float)
T_umbral = c3[c3[:, 1] < 1e-3, 0].min()
sel = (c3[:, 1] > 0.05) & (c3[:, 1] < 0.45)
p = np.polyfit(c3[sel, 0], c3[sel, 1]**2, 1)
anotar(f"  T_N por umbral (primer T con mbar < 1e-3) = {T_umbral:.3f}")
anotar(f"  T_N por ajuste de m^2 vs T ({sel.sum()} puntos) = {-p[1]/p[0]:.4f}; pendiente = {p[0]:.3f} "
       f"(teoria -5/2)")
anotar(f"  T_N teorica = {TN:.4f}")

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
Tf = np.linspace(0.05, 2.5, 500)
ax = axs[0]
ax.plot(Tf, [m_teorica(t) for t in Tf], "-", color=OSC, lw=1, label=r"teoría: $m=L(2Jm/T)$")
ax.plot(c3[:, 0], c3[:, 1], "s", color=AZUL, ms=3, label="SOR, arranque ordenado")
ax.plot(c3[:, 0], c3[:, 2], "o", mfc="none", color=GRIS, ms=4, label="SOR, arranque aleatorio")
ax.axvline(TN, ls=":", color=GRIS)
ax.text(TN + 0.05, 0.35, r"$T_N=2J/3$", fontsize=8)
ax.set_xlabel("temperatura $T$")
ax.set_ylabel(r"$\bar m$")
ax.legend(loc="upper right")
ax.text(-0.18, 1.02, "a", transform=ax.transAxes, fontsize=11, fontweight="bold")
ax = axs[1]
ax.plot(c3[:, 0], c3[:, 5], "s-", color=AZUL, ms=3, lw=1, label="arranque ordenado")
ax.plot(c3[:, 0], c3[:, 7], "o-", color=GRIS, mfc="none", ms=3.5, lw=0.8, label="arranque aleatorio")
ax.axvline(TN, ls=":", color=GRIS)
ax.set_yscale("log")
ax.set_xlabel("temperatura $T$")
ax.set_ylabel(rf"iteraciones ($\omega={W_OPT}$)")
ax.legend(loc="upper right")
ax.text(-0.18, 1.02, "b", transform=ax.transAxes, fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "fig6_temperatura.png")
plt.close(fig)


# ================= C4: campo externo =================
anotar(f"\nC4: campo H = {HCAMPO} a T = {T0}, omega = {W_OPT}, max_iter = 20000")
#Ordenado: se enciende el campo sobre el estado de 120 grados ya convergido
mH_or, kH_or, okH_or = solve_sor_kagome(vecinos, T=T0, omega=W_OPT, H_ext=HCAMPO,
                                        m0=m_or, max_iter=20000)
mH_az, kH_az, okH_az = solve_sor_kagome(vecinos, T=T0, omega=W_OPT, H_ext=HCAMPO, max_iter=20000)
for nombre, m0c, mH, k, ok in [("ordenado", m_or, mH_or, kH_or, okH_or),
                               ("aleatorio", m_az, mH_az, kH_az, okH_az)]:
    o0, o = observables(m0c), observables(mH)
    anotar(f"  {nombre}: sin campo M = ({o0['M'][0]:+.2e}, {o0['M'][1]:+.2e}); "
           f"con campo M = ({o['M'][0]:+.5f}, {o['M'][1]:+.1e}), iter={k}, conv={ok}")
    anotar(f"     chi = {o['M'][0]/HCAMPO[0]:.4f}; mbar = {o['mbar']:.5f}; "
           f"subredes AB/BC/CA = {o['AB']:.2f}/{o['BC']:.2f}/{o['CA']:.2f}")
anotar(f"  suma de triangulo (ordenado, con campo): {np.linalg.norm(mH_or[tri].sum(axis=1), axis=1).mean():.5f} "
       f"(teoria H/2J = {HCAMPO[0]/(2*J):.3f})")

anotar("  susceptibilidad chi = Mx/H vs T:")
anotar("     T    chi_ord   chi_azar  chi_teo   it_ord  it_azar")
c4 = []
for T in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8, 1.0, 1.5, 2.0, 2.5]:
    m_sin, _, _ = solve_sor_kagome(vecinos, T=T, omega=W_OPT, m0=arranque_120(), max_iter=20000)
    mo, ko, oko = solve_sor_kagome(vecinos, T=T, omega=W_OPT, H_ext=HCAMPO, m0=m_sin, max_iter=20000)
    ma, ka, oka = solve_sor_kagome(vecinos, T=T, omega=W_OPT, H_ext=HCAMPO, max_iter=20000)
    teo = 1/(6*J) if T < TN else 1/(3*T + 4*J)
    c4.append((T, mo.mean(0)[0]/HCAMPO[0], ma.mean(0)[0]/HCAMPO[0], teo))
    anotar(f"   {T:4.2f}  {c4[-1][1]:.4f}   {c4[-1][2]:.4f}   {teo:.4f}  "
           f"{ko:6d}{'' if oko else '(X)'} {ka:6d}{'' if oka else '(X)'}")
c4 = np.array(c4)

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axs[0]
for t in tri[0::2]:
    ax.fill(*pos[t].T, color="#F1EFE8", zorder=0)
for s in range(3):
    sel = sub == s
    ax.quiver(pos[sel, 0], pos[sel, 1], mH_or[sel, 0], mH_or[sel, 1], color=COL[s],
              angles="xy", scale_units="xy", scale=1.4, pivot="middle", width=0.008)
ax.annotate("", xy=(0.95, 0.04), xytext=(0.72, 0.04), xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", lw=1.5, color=OSC))
ax.text(0.72, 0.08, r"$\mathbf{H}_{ext}$", fontsize=8, transform=ax.transAxes)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title(r"Ordenado con $\mathbf{H}_{ext}=(0.2,0)$", fontsize=9)
ax.text(-0.02, 1.04, "a", transform=ax.transAxes, fontsize=11, fontweight="bold")
ax = axs[1]
Tp = np.linspace(TN, 2.5, 200)
ax.plot(Tp, 1/(3*Tp + 4*J), "-", color=OSC, lw=1, label=r"teoría $1/(3T+4J)$")
ax.plot([0.05, TN], [1/6, 1/6], "--", color=OSC, lw=1, label=r"teoría $1/(6J)$")
ax.plot(c4[:, 0], c4[:, 1], "s", color=AZUL, ms=3.5, label="SOR, arranque ordenado")
ax.plot(c4[:, 0], c4[:, 2], "o", mfc="none", color=GRIS, ms=4.5, label="SOR, arranque aleatorio")
ax.axvline(TN, ls=":", color=GRIS)
ax.set_xlabel("temperatura $T$")
ax.set_ylabel(r"$\chi = M_x/H$")
ax.legend(loc="upper right")
ax.text(-0.18, 1.02, "b", transform=ax.transAxes, fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "fig7_campo.png")
plt.close(fig)


# ================= Extra 1: omega optimo vs T =================
anotar("\nEXTRA 1: iteraciones vs omega a varias T (arranque ordenado, max_iter = 20000)")
W_E = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 1.9]
anotar("     T  | " + " ".join(f"{w:>6}" for w in W_E) + " | w_opt")
fig, ax = plt.subplots(figsize=(3.6, 2.7))
colores = plt.cm.viridis(np.linspace(0, 0.9, 7))
for T, c in zip([0.3, 0.5, 0.65, 0.7, 0.8, 1.0, 1.5], colores):
    its = []
    for w in W_E:
        _, k, ok = solve_sor_kagome(vecinos, T=T, omega=w, m0=arranque_120(), max_iter=20000)
        its.append(k if ok else np.nan)
    wbest = W_E[int(np.nanargmin(its))]
    anotar(f"   {T:4.2f} | " + " ".join(f"{k:6.0f}" if np.isfinite(k) else "   (X)" for k in its) + f" | {wbest}")
    ax.plot(W_E, its, "o-", color=c, ms=3, lw=1, label=f"$T={T}$")
ax.set_yscale("log")
ax.set_yticks([20, 50, 100, 200, 500])
ax.set_yticklabels(["20", "50", "100", "200", "500"])
ax.minorticks_off()
ax.set_xlabel(r"$\omega$")
ax.set_ylabel("iteraciones")
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.savefig(FIG / "fig8_omega_T.png")
plt.close(fig)


# ================= Extra 2: Jacobi, Gauss-Seidel y SOR =================
anotar("\nEXTRA 2: Jacobi vs Gauss-Seidel vs SOR (arranque ordenado, max_iter = 20000)")
anotar("     T  | Jacobi(w=1) | Jacobi(w=0.6) | GS(w=1) | SOR(w=" + str(W_OPT) + ") | 4J/3T")
for T in [0.5, 0.8, 1.0, 1.5, 2.0]:
    fila = []
    for metodo, w in [(jacobi, 1.0), (jacobi, 0.6)]:
        _, k, ok = metodo(arranque_120(), T=T, omega=w, max_iter=20000)
        fila.append(f"{k}" if ok else f"{k}(X)")
    for w in [1.0, W_OPT]:
        _, k, ok = solve_sor_kagome(vecinos, T=T, omega=w, m0=arranque_120(), max_iter=20000)
        fila.append(f"{k}" if ok else f"{k}(X)")
    anotar(f"   {T:4.2f} | {fila[0]:>11} | {fila[1]:>13} | {fila[2]:>7} | {fila[3]:>9} | {4*J/(3*T):.3f}")

archivo.close()
print("\nListo: figuras en 'figuras/' y numeros en 'resultados.txt'")
