"""
Práctica: Transmón acoplado a un modo bosónico (cQED)
Física Computacional - Parte A (autovalores) y Parte B (dinámica, solve_ivp)
Ejecutar:  python transmon_cqed.py   (genera figuras .png)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import eigh

# ============================================================
# PARTE A  -  Espectro del transmón (ecuación de Mathieu)
# ============================================================
Ec = 1.0   # unidad de energía: todo se mide en múltiplos de Ec

def hamiltoniano_transmon(N, Ej, ng, Ec=1.0):
    """H = 4Ec(-i d/dphi - ng)^2 - Ej cos(phi), diferencias finitas periódicas."""
    h = 2*np.pi/N
    phi = -np.pi + h*np.arange(N)            # N puntos, SIN repetir el extremo (periodicidad)
    I = np.eye(N)
    # derivadas con vecinos j+1 y j-1 (np.roll hace la periodicidad automática)
    D1 = (np.roll(I, -1, axis=1) - np.roll(I, 1, axis=1)) / (2*h)        # d/dphi
    D2 = (np.roll(I, -1, axis=1) - 2*I + np.roll(I, 1, axis=1)) / h**2   # d²/dphi²
    # Ec. (2):  -4Ec ψ'' + 8i Ec ng ψ' + (4Ec ng² - Ej cos φ) ψ
    H = -4*Ec*D2 + 8j*Ec*ng*D1 + np.diag(4*Ec*ng**2 - Ej*np.cos(phi))
    return H

def niveles(N, Ej, ng, k=4):
    return eigh(hamiltoniano_transmon(N, Ej, ng), eigvals_only=True, subset_by_index=[0, k-1])

# ---- Fase 1.2 : barrido en ng para 3 regímenes ----
N = 200
ngs = np.linspace(-0.5, 0.5, 101)
regimenes = {"Qubit de carga (EJ/EC=1)": 1, "Intermedio (EJ/EC=10)": 10, "Transmón (EJ/EC=50)": 50}

fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
print("=== PARTE A ===")
for ax, (nombre, Ej) in zip(axs, regimenes.items()):
    E = np.array([niveles(N, Ej, ng) for ng in ngs])          # (len(ngs), 4)
    for m in range(4):
        ax.plot(ngs, E[:, m] - E[:, 0].mean(), label=f"$E_{m}$")
    ax.set_title(nombre); ax.set_xlabel("$n_g$"); ax.set_ylabel("$E/E_C$"); ax.legend()
    # ---- Fase 1.3: frecuencia, anarmonicidad y dispersión de carga ----
    w01 = E[:, 1] - E[:, 0]
    alfa = (E[:, 2] - E[:, 1]) - (E[:, 1] - E[:, 0])
    disp = w01.max() - w01.min()
    print(f"{nombre:28s} w01 medio={w01.mean():7.3f} Ec | dispersión de carga={disp:9.2e} Ec | "
          f"alfa medio={alfa.mean():7.3f} Ec | alfa/(-Ec)={-alfa.mean():5.2f}")
plt.tight_layout(); plt.savefig("A_bandas_energia.png", dpi=150); plt.close()

# ---- Convergencia respecto a N ----
print("\nConvergencia en N (EJ/EC=50, ng=0):")
Ns = [20, 30, 50, 100, 200, 400]
E01 = []
for n in Ns:
    E = niveles(n, 50, 0.0); E01.append(E[1]-E[0])
    print(f"  N={n:4d}  w01={E01[-1]:.8f} Ec")
plt.figure(figsize=(5, 3.8))
plt.semilogy(Ns[:-1], np.abs(np.array(E01[:-1]) - E01[-1]) + 1e-16, "o-")
plt.xlabel("N"); plt.ylabel(r"$|\omega_{01}(N)-\omega_{01}(400)|/E_C$"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("A_convergencia_N.png", dpi=150); plt.close()

# ============================================================
# PARTE B  -  Jaynes-Cummings con solve_ivp (hbar = 1, tiempos en ns, frecuencias en rad/ns)
# ============================================================
Nmax = 20
dimF = Nmax + 1                                   # |n> con n = 0..20
wq = 2*np.pi*5.0                                  # rad/ns  (5 GHz)
g  = 2*np.pi*0.05                                 # rad/ns  (50 MHz)

a  = np.diag(np.sqrt(np.arange(1, dimF)), k=1)    # operador de aniquilación
Ifock = np.eye(dimF)
# qubit: índice 0 = |g>, 1 = |e>
sz = np.diag([-1.0, 1.0])                         # σz|e>=+|e>
sm = np.array([[0, 1], [0, 0]], float)            # σ- |e> = |g>
Iq = np.eye(2)
# orden del producto tensorial: (qubit) ⊗ (Fock)  -> índice = q*dimF + n
A  = np.kron(Iq, a)
SZ = np.kron(sz, Ifock)
SM = np.kron(sm, Ifock)
NUM = A.conj().T @ A

def H_JC(wr):
    return wr*NUM + 0.5*wq*SZ + g*(A.conj().T @ SM + A @ SM.conj().T)

def evolucionar(H, psi0, t_final, npts=2000):
    """Resuelve i dψ/dt = Hψ con solve_ivp (Runge-Kutta de alto orden DOP853)."""
    f = lambda t, psi: -1j*(H @ psi)
    t = np.linspace(0, t_final, npts)
    sol = solve_ivp(f, (0, t_final), psi0.astype(complex), t_eval=t,
                    method="DOP853", rtol=1e-10, atol=1e-12)
    return sol.t, sol.y            # y: (dim, npts)

def ket(q, n):                     # |q>⊗|n>
    v = np.zeros(2*dimF, complex); v[q*dimF + n] = 1; return v

def estado_coherente(alpha):
    n = np.arange(dimF)
    fact = np.cumprod(np.r_[1.0, np.arange(1, dimF, dtype=float)])   # floats: evita desbordamiento en Windows
    c = np.exp(-abs(alpha)**2/2) * alpha**n / np.sqrt(fact)
    return c/np.linalg.norm(c)     # renormaliza por el truncamiento

Pe_op = np.kron(np.diag([0, 1.0]), Ifock)         # proyector sobre |e>

def observables(psi):
    Pe  = np.real(np.einsum("it,ij,jt->t", psi.conj(), Pe_op, psi))
    nav = np.real(np.einsum("it,ij,jt->t", psi.conj(), NUM, psi))
    norma = np.real(np.sum(abs(psi)**2, axis=0))
    return Pe, nav, norma

print("\n=== PARTE B ===")
# ---- 1) Resonante: |e,0> ----
t, psi = evolucionar(H_JC(wq), ket(1, 0), 50)
Pe, nav, norma = observables(psi)
# frecuencia de oscilación por FFT de Pe(t)
dt = t[1]-t[0]
F = np.abs(np.fft.rfft(Pe - Pe.mean())); fr = np.fft.rfftfreq(len(t), dt)    # ciclos/ns = GHz
f_osc = fr[np.argmax(F)]
print(f"[Rabi vacío] frecuencia de Pe(t) = {f_osc*1e3:.1f} MHz ; 2g/2π = {2*0.05*1e3:.1f} MHz ;  |norma-1|max = {abs(norma-1).max():.1e}")
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(t, Pe, label=r"$P_e(t)$"); ax.plot(t, nav, "--", label=r"$\langle n\rangle(t)$")
ax.set_xlabel("t (ns)"); ax.legend(); ax.set_title("Oscilaciones de Rabi del vacío (resonante)")
plt.tight_layout(); plt.savefig("B1_rabi_vacio.png", dpi=150); plt.close()

# ---- 2) Colapso y resurgimiento: |e>⊗|α>, |α|²=4 ----
psi0 = np.kron([0, 1.0], estado_coherente(2.0)).astype(complex)
t, psi = evolucionar(H_JC(wq), psi0, 150, 6000)
Pe, nav, norma = observables(psi)
t_rev = 2*np.pi*np.sqrt(4)/ (g)        # t_r = 2π√n̄ / g  (g en rad/ns)
print(f"[Colapso/resurgimiento] t_rev teórico ≈ {t_rev:.1f} ns ; |norma-1|max = {abs(norma-1).max():.1e}")
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(t, Pe); ax.set_xlabel("t (ns)"); ax.set_ylabel("$P_e(t)$")
for k in (1, 2, 3): ax.axvline(k*t_rev, color="gray", ls=":", lw=.8)
ax.set_title("Colapso y resurgimiento (líneas: $t_r = 2\\pi\\sqrt{\\bar n}/g$ y múltiplos)")
plt.tight_layout(); plt.savefig("B2_colapso_resurgimiento.png", dpi=150); plt.close()

# ---- 3) Dispersivo: (|g>+|e>)/√2 ⊗ |α> ----
wr = 2*np.pi*6.0
Delta = wq - wr
chi = g**2/Delta
psi0 = np.kron(np.array([1, 1])/np.sqrt(2), estado_coherente(2.0)).astype(complex)
t, psi = evolucionar(H_JC(wr), psi0, 300, 3000)
Pg_op = np.kron(np.diag([1.0, 0]), Ifock)
a_g = np.einsum("it,ij,jt->t", psi.conj(), Pg_op @ A, psi)      # <a> condicionado a |g>
a_e = np.einsum("it,ij,jt->t", psi.conj(), Pe_op @ A, psi)      # <a> condicionado a |e>
# ponemos el sistema en el marco que gira con wr para ver solo el desfase
fase_g = np.unwrap(np.angle(a_g*np.exp(1j*wr*t)))
fase_e = np.unwrap(np.angle(a_e*np.exp(1j*wr*t)))
dif = fase_e - fase_g
pend = np.polyfit(t[:500], dif[:500], 1)[0]
print(f"[Dispersivo] Δ/2π={Delta/2/np.pi:.2f} GHz ; χ=g²/Δ → χ/2π={chi/2/np.pi*1e3:.2f} MHz ; "
      f"separación de fase esperada |2χ|={abs(2*chi):.4f} rad/ns ; medida={abs(pend):.4f} rad/ns")
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].plot(t, fase_g, label="qubit en |g>"); axs[0].plot(t, fase_e, label="qubit en |e>")
axs[0].set_xlabel("t (ns)"); axs[0].set_ylabel("fase de $\\langle a\\rangle$ (rad)"); axs[0].legend()
axs[1].plot(np.real(a_g*np.exp(1j*wr*t)), np.imag(a_g*np.exp(1j*wr*t)), label="|g>")
axs[1].plot(np.real(a_e*np.exp(1j*wr*t)), np.imag(a_e*np.exp(1j*wr*t)), label="|e>")
axs[1].set_xlabel("Re⟨a⟩"); axs[1].set_ylabel("Im⟨a⟩"); axs[1].set_aspect("equal"); axs[1].legend()
axs[1].set_title("Espacio de fases de la cavidad")
plt.tight_layout(); plt.savefig("B3_dispersivo.png", dpi=150); plt.close()
print("\nFiguras guardadas.")