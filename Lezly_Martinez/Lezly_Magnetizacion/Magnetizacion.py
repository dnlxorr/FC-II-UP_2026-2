"""Actividad SOR - Mn3NiN (111), red de Kagome. Python 3 + numpy + matplotlib."""
import math
import numpy as np
import matplotlib.pyplot as plt

L = 6
J = 1.0

# ---------------- Parte A: red de Kagome ----------------
def build_kagome(L):
    idx = lambda i, j, s: 3*((i % L)*L + (j % L)) + s      # s: 0=A, 1=B, 2=C
    nb = [None]*(3*L*L)
    for i in range(L):
        for j in range(L):
            nb[idx(i,j,0)] = [idx(i,j,1), idx(i-1,j,1), idx(i,j,2), idx(i,j-1,2)]
            nb[idx(i,j,1)] = [idx(i,j,0), idx(i+1,j,0), idx(i,j,2), idx(i+1,j-1,2)]
            nb[idx(i,j,2)] = [idx(i,j,0), idx(i,j+1,0), idx(i,j,1), idx(i-1,j+1,1)]
    return nb

def positions(L):
    rs = [(0, 0), (0.5, 0), (0.25, math.sqrt(3)/4)]
    return np.array([(i + j/2 + rs[s][0], math.sqrt(3)/2*j + rs[s][1])
                     for i in range(L) for j in range(L) for s in range(3)])

def check_lattice(nb):
    assert all(len(v) == 4 for v in nb)
    assert all(i in nb[j] for i in range(len(nb)) for j in nb[i])   # simetria
    print("Red OK: 4 vecinos por sitio y lista simetrica. N =", len(nb))

# ---------------- Parte B: SOR ----------------
def langevin(x):
    if x < 1e-6:
        return x/3.0
    return 1.0/math.tanh(x) - 1.0/x

def solve_sor_kagome(nb, J=1.0, T=0.5, H_ext=(0.0, 0.0), omega=1.2,
                     tol=1e-6, max_iter=5000, seed=42, m0=None):
    """Mismo algoritmo del enunciado (orden lexicografico, Gauss-Seidel + SOR),
    escrito con floats de Python para que sea rapido. m0: estado inicial opcional."""
    N = len(nb)
    if m0 is None:
        rng = np.random.RandomState(seed)
        ang = rng.uniform(0, 2*np.pi, N)
        m0 = 0.5*np.column_stack((np.cos(ang), np.sin(ang)))
    mx = list(m0[:, 0]); my = list(m0[:, 1])
    for k in range(1, max_iter+1):
        max_diff = 0.0
        for i in range(N):
            sx = sy = 0.0
            for j in nb[i]:
                sx += mx[j]; sy += my[j]
            hx = -J*sx + H_ext[0]; hy = -J*sy + H_ext[1]
            hn = math.hypot(hx, hy)
            if hn > 1e-12:
                f = langevin(hn/T)/hn; gx = f*hx; gy = f*hy
            else:
                gx = gy = 0.0
            nx = (1-omega)*mx[i] + omega*gx
            ny = (1-omega)*my[i] + omega*gy
            d = math.hypot(nx-mx[i], ny-my[i])
            if d > max_diff: max_diff = d
            mx[i] = nx; my[i] = ny
        if max_diff < tol:
            return np.column_stack((mx, my)), k, True
    return np.column_stack((mx, my)), max_iter, False

def init_q0(N, seed=0, amp=0.5, noise=0.1):
    """Estado de 120 grados (q=0) con ruido: A=0, B=120, C=240 grados."""
    rng = np.random.RandomState(seed)
    a = np.array([[0, 2*np.pi/3, 4*np.pi/3][n % 3] for n in range(N)]) + rng.normal(0, noise, N)
    return amp*np.column_stack((np.cos(a), np.sin(a)))

# ---------------- Estadisticos ----------------
def tri_stats(m, L):
    idx = lambda i, j, s: 3*((i % L)*L + (j % L)) + s
    ang, S = [], []
    for i in range(L):
        for j in range(L):
            for t in ([idx(i,j,0), idx(i,j,1), idx(i,j,2)],        # triangulo up
                      [idx(i,j,0), idx(i-1,j,1), idx(i,j-1,2)]):   # triangulo down
                a, b, c = m[t]
                for u, v in ((a,b), (b,c), (a,c)):
                    cs = u @ v/np.linalg.norm(u)/np.linalg.norm(v)
                    ang.append(np.degrees(np.arccos(np.clip(cs, -1, 1))))
                S.append(np.linalg.norm(a+b+c))
    return np.array(ang), np.array(S)

def resumen(m):
    M = m.mean(axis=0)
    mbar = np.linalg.norm(m, axis=1).mean()
    ang, S = tri_stats(m, L)
    return M, mbar, ang, S

if __name__ == "__main__":
    nb = build_kagome(L); N = len(nb); P = positions(L)
    check_lattice(nb)
    NS = 20      # semillas para C1 (baja a 5 si quieres que corra mas rapido)

    # ---------- C1: iteraciones vs omega (T=0.5, H=0) ----------
    omegas = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.7, 1.75, 1.8, 1.85, 1.9, 2.0]
    mean_it, std_it = [], []
    print("\nC1: omega, iteraciones medias, desv, convergidas")
    for w in omegas:
        r = [solve_sor_kagome(nb, T=0.5, omega=w, seed=s) for s in range(NS)]
        its = [x[1] for x in r]
        mean_it.append(np.mean(its)); std_it.append(np.std(its))
        print(w, round(np.mean(its)), round(np.std(its)), sum(x[2] for x in r), "/", NS)
    plt.figure(figsize=(6, 4))
    plt.errorbar(omegas, mean_it, yerr=std_it, fmt='o-', capsize=3)
    plt.yscale('log'); plt.xlabel(r'$\omega$'); plt.ylabel('iteraciones'); plt.grid(alpha=.3)
    plt.title(f'C1: T=0.5, media de {NS} semillas'); plt.tight_layout(); plt.savefig('C1.png', dpi=130)

    # ---------- C2: estado magnetico (T=0.5, omega=1.8) ----------
    print("\nC2: estado magnetico")
    m_r, k, _ = solve_sor_kagome(nb, T=0.5, omega=1.8, seed=42)
    m_q, k2, _ = solve_sor_kagome(nb, T=0.5, omega=1.8, m0=init_q0(N), max_iter=50000)
    for nombre, m in (("aleatorio (semilla 42)", m_r), ("q=0 con ruido", m_q)):
        M, mbar, ang, S = resumen(m)
        sub = [m[s::3].mean(axis=0) for s in range(3)]
        angsub = [math.degrees(math.acos(np.clip(u @ v/np.linalg.norm(u)/np.linalg.norm(v), -1, 1)))
                  for u, v in ((sub[0], sub[1]), (sub[1], sub[2]), (sub[0], sub[2]))]
        print(f"{nombre}: |M|={np.linalg.norm(M):.2e} mbar={mbar:.4f} "
              f"angulo medio={ang.mean():.2f} desv={ang.std():.2f} "
              f"dentro de +-5 grados={np.mean(abs(ang-120) < 5):.2f} <|S|>={S.mean():.4f} "
              f"angulos entre subredes={[round(a, 1) for a in angsub]}")
    cols = ['tab:red', 'tab:green', 'tab:blue']
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for ax, m, t in zip(axs, (m_r, m_q), ('Aleatorio (semilla 42)', 'q=0 con ruido')):
        for s in range(3):
            ax.quiver(P[s::3, 0], P[s::3, 1], m[s::3, 0], m[s::3, 1], color=cols[s],
                      angles='xy', scale_units='xy', scale=2.2, width=.006, label='ABC'[s])
        ax.set_aspect('equal'); ax.set_title(t); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig('C2_quiver.png', dpi=130)

    # ---------- C3: mbar vs T ----------
    print("\nC3: T, mbar (media 5 semillas), iteraciones")
    Ts = [0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.62, 0.64, 0.65, 0.66, 0.67, 0.68, 0.7, 0.8, 1.0, 1.5, 2.0, 2.5]
    mb = []
    for T in Ts:
        w = 1.4 if T <= 0.3 else 1.8          # omega=1.8 diverge a T bajas
        r = [solve_sor_kagome(nb, T=T, omega=w, seed=s, max_iter=30000) for s in range(5)]
        mb.append(np.mean([np.linalg.norm(x[0], axis=1).mean() for x in r]))
        print(T, round(mb[-1], 4), int(np.mean([x[1] for x in r])))
    plt.figure(figsize=(6, 4)); plt.plot(Ts, mb, 'o')
    plt.axvline(2/3, color='gray', ls=':'); plt.xlabel('T'); plt.ylabel(r'$\bar m$'); plt.grid(alpha=.3)
    plt.title(r'C3: $\bar m$ vs T  (T_N = 2J/3)'); plt.tight_layout(); plt.savefig('C3.png', dpi=130)

    # ---------- C4: campo externo ----------
    print("\nC4: Hx, Mx, My, mbar, iteraciones (T=0.5, omega=1.8, 5 semillas)")
    for H in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]:
        r = [solve_sor_kagome(nb, T=0.5, omega=1.8, H_ext=(H, 0.0), seed=s, max_iter=50000) for s in range(5)]
        Mx = np.mean([x[0].mean(axis=0)[0] for x in r]); My = np.mean([x[0].mean(axis=0)[1] for x in r])
        mbar = np.mean([np.linalg.norm(x[0], axis=1).mean() for x in r])
        print(H, f"Mx={Mx:.5f} My={My:.1e} mbar={mbar:.4f} its={int(np.mean([x[1] for x in r]))}")
    plt.show()