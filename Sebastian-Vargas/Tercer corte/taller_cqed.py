# ==============================================================
#  Fisica Computacional 2
#  Dinamica de un transmon acoplado a un modo bosonico (cQED)
#
#  Fase 1: espectro del transmon (problema de autovalores)
#  Fase 2: dinamica transmon-cavidad (problema de valor inicial)
#  Extension: decoherencia con la ecuacion maestra de Lindblad
#
#  Al ejecutarlo imprime los resultados y guarda 6 figuras .png
# ==============================================================

import numpy as np
import matplotlib.pyplot as plt
from math import factorial

#Estilo sencillo para las graficas
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


# ==============================================================
#  FASE 1: ESPECTRO DEL TRANSMON
# ==============================================================

EC = 1.0     #Todas las energias se miden en unidades de EC
N = 200      #Numero de puntos de la malla en phi


#Matriz del Hamiltoniano, ec. (2) del taller, con diferencias centradas
def hamiltoniano_transmon(EJ, ng, N=N):
    h = 2*np.pi/N                      #Paso de la malla
    phi = -np.pi + h*np.arange(N)      #Malla en [-pi, pi), sin repetir pi
    I = np.eye(N)
    S = np.roll(I, 1, axis=1)          #Desplazamiento: (S psi)_j = psi_{j+1}
                                       #np.roll da la vuelta: frontera periodica
    D2 = (S - 2*I + S.T)/h**2          #Segunda derivada centrada
    D1 = (S - S.T)/(2*h)               #Primera derivada centrada
    V = np.diag(4*EC*ng**2 - EJ*np.cos(phi))
    return -4*EC*D2 + 8j*EC*ng*D1 + V  #Matriz hermitica


#Los 4 primeros autovalores (eigvalsh los entrega ordenados)
def niveles(EJ, ng, N=N):
    return np.linalg.eigvalsh(hamiltoniano_transmon(EJ, ng, N))[:4]


#Frecuencia del qubit, anarmonicidad y dispersion de carga
def cantidades(EJ, N=N):
    E0 = niveles(EJ, 0.0, N)           #Niveles en ng = 0
    E5 = niveles(EJ, 0.5, N)           #Niveles en ng = 0.5
    w01 = E0[1] - E0[0]                #w01 = (E1 - E0)/hbar
    alfa = (E0[2] - E0[1]) - (E0[1] - E0[0])
    disp = abs((E5[1] - E5[0]) - w01)  #Cuanto cambia w01 con ng
    return w01, alfa, disp


razones = [1, 10, 50]                  #EJ/EC: carga, intermedio, transmon

#--- Barrido en ng: bandas de energia Em(ng) ---
ngs = np.linspace(-0.5, 0.5, 101)
bandas = {}
for r in razones:
    bandas[r] = np.array([niveles(r*EC, ng) for ng in ngs])

#--- Anarmonicidad y dispersion ---
print("FASE 1 (N = 200)")
print(" EJ/EC    w01/EC    alfa/EC   dispersion/EC")
for r in razones:
    w01, alfa, disp = cantidades(r*EC)
    print(f"{r:5d} {w01:10.4f} {alfa:10.4f} {disp:13.3e}")

#--- Convergencia respecto a N ---
#Se duplica N y se mira cuanto cambia el resultado: d(N) = |Q(N) - Q(N/2)|
Ns = [25, 50, 100, 200]
print("\nConvergencia: valores de w01/EC y dispersion/EC para cada N")
conv = {}
for r in razones:
    conv[r] = np.array([cantidades(r*EC, n) for n in Ns])
    for n, (w01, alfa, disp) in zip(Ns, conv[r]):
        print(f" EJ/EC = {r:2d}  N = {n:3d}  w01 = {w01:.6f}"
              f"  alfa = {alfa:.6f}  disp = {disp:.3e}")

#Grafica 1: bandas de energia
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.4))
for k, r in enumerate(razones):
    E = bandas[r]
    E01 = E[50, 1] - E[50, 0]          #w01 en ng = 0 (indice 50)
    for m in range(4):
        y = (E[:, m] - E[:, 0].min())/E01
        ax[k].plot(ngs, y)
        if k == 2:                     #Nombre de cada nivel a la derecha
            ax[k].text(0.53, y[-1], f"$E_{m}$", va="center", fontsize=8)
    ax[k].set_title(f"$E_J/E_C = {r}$")
    ax[k].set_xlabel("$n_g$")
    ax[k].margins(y=0.08)
ax[0].set_ylabel("$(E_m - E_{0,\\min})/E_{01}$")
fig.tight_layout()
fig.savefig("fig1_bandas.png")

#Grafica 2: convergencia (cambio al duplicar N)
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
Nd = np.array(Ns[1:])
for r in razones:
    dw = abs(np.diff(conv[r][:, 0]))   #|w01(N) - w01(N/2)|
    da = abs(np.diff(conv[r][:, 1]))   #|alfa(N) - alfa(N/2)|
    ax[0].loglog(Nd, dw, "o-", label=f"$E_J/E_C = {r}$")
    ax[1].loglog(Nd, da, "o-", label=f"$E_J/E_C = {r}$")
for k in range(2):
    ax[k].loglog(Nd, 0.5*(Nd/50.0)**-2, "k--", label="pendiente $-2$")
    ax[k].set_xlabel("$N$")
    ax[k].set_xticks(Nd, [str(x) for x in Nd])   #Marcas en 50, 100, 200
    ax[k].minorticks_off()
ax[0].set_ylabel("$|\\omega_{01}(N)-\\omega_{01}(N/2)|\\,/E_C$")
ax[1].set_ylabel("$|\\alpha(N)-\\alpha(N/2)|\\,/E_C$")
fig.tight_layout()
h_, l_ = ax[0].get_legend_handles_labels()       #Leyenda debajo de las graficas
fig.legend(h_, l_, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.02))
fig.savefig("fig2_convergencia.png")


# ==============================================================
#  FASE 2: DINAMICA TRANSMON-CAVIDAD (JAYNES-CUMMINGS)
# ==============================================================

#Parametros: hbar = 1, tiempo en ns, frecuencias en rad/ns
wq = 2*np.pi*5.0          #Frecuencia del qubit
g = 2*np.pi*0.05          #Acoplamiento
Nmax = 20                 #Maximo numero de fotones
nf = Nmax + 1             #Estados de la cavidad: n = 0, 1, ..., Nmax
n = np.arange(nf)

#Operadores de la cavidad
a = np.diag(np.sqrt(np.arange(1, nf)), 1)   #Aniquilacion: a|n> = sqrt(n)|n-1>
ad = a.T                                     #Creacion
If = np.eye(nf)

#Operadores del qubit en la base (g, e)
sz = np.diag([-1.0, 1.0])                    #sigma_z
sp = np.array([[0.0, 0.0], [1.0, 0.0]])      #sigma_+ = |e><g|
sm = sp.T                                    #sigma_- = |g><e|
Iq = np.eye(2)

#Orden del vector de estado: (c_g0, ..., c_g20, c_e0, ..., c_e20)
#El producto de Kronecker kron(qubit, cavidad) respeta ese orden


#Hamiltoniano de Jaynes-Cummings en el marco que rota a wr
#(se quita wr*N, con N el numero de excitaciones, que se conserva)
def hamiltoniano_JC(wr):
    D = wq - wr                                  #Desintonia
    return (D/2*np.kron(sz, If)
            + g*(np.kron(sp, a) + np.kron(sm, ad)))


#Runge-Kutta de 4o orden para dc/dt = -i H c
def rk4(H, c0, tf, dt=0.01):
    f = lambda c: -1j*(H @ c)
    pasos = int(round(tf/dt))
    t = np.linspace(0, tf, pasos + 1)
    C = np.zeros((pasos + 1, len(c0)), dtype=complex)
    C[0] = c0
    for i in range(pasos):
        c = C[i]
        k1 = f(c)
        k2 = f(c + dt/2*k1)
        k3 = f(c + dt/2*k2)
        k4 = f(c + dt*k3)
        C[i+1] = c + dt/6*(k1 + 2*k2 + 2*k3 + k4)
    return t, C


#Observables: Pe = suma |c_e,n|^2 ; <n> = suma n |c_n|^2 ; norma
def Pe(C):
    return np.sum(abs(C[:, nf:])**2, axis=1)

def n_medio(C):
    return abs(C[:, :nf])**2 @ n + abs(C[:, nf:])**2 @ n

def norma(C):
    return np.sum(abs(C)**2, axis=1)


#<a> calculado solo en la parte del estado con el qubit en q (0 = g, 1 = e)
def a_condicionado(C, q):
    c = C[:, q*nf:(q+1)*nf]
    suma = np.sum(np.conj(c[:, :-1])*c[:, 1:]*np.sqrt(n[1:]), axis=1)
    return suma/np.sum(abs(c)**2, axis=1)


#Estado coherente |alfa> truncado en Nmax
def coherente(alfa):
    fact = np.array([float(factorial(k)) for k in n])
    c = np.exp(-abs(alfa)**2/2)*alfa**n/np.sqrt(fact)
    return c/np.linalg.norm(c)


#Estados base
qg = np.array([1.0, 0.0])                    #|g>
qe = np.array([0.0, 1.0])                    #|e>
vacio = np.zeros(nf)                         #|0> de la cavidad
vacio[0] = 1.0

print("\nFASE 2")

#--- 1. Regimen resonante: |e,0>, t en [0, 50] ns ---
H1 = hamiltoniano_JC(wq)
t1, C1 = rk4(H1, np.kron(qe, vacio).astype(complex), 50)
P = Pe(C1) - Pe(C1).mean()
f = np.fft.rfftfreq(len(t1), t1[1] - t1[0])  #Frecuencias en GHz
fpico = f[np.argmax(abs(np.fft.rfft(P)))]
print(f"1) frecuencia de Pe = {2*np.pi*fpico:.4f} rad/ns ; 2g = {2*g:.4f} rad/ns")

#--- 2. Colapso y resurgimiento: |e> x |alfa>, |alfa|^2 = 4 ---
H2 = hamiltoniano_JC(wq)
t2, C2 = rk4(H2, np.kron(qe, coherente(2.0)).astype(complex), 150)

#--- 3. Regimen dispersivo: wr/2pi = 6 GHz ---
wr3 = 2*np.pi*6.0
H3 = hamiltoniano_JC(wr3)
psi0 = np.kron((qg + qe)/np.sqrt(2), coherente(2.0)).astype(complex)
t3, C3 = rk4(H3, psi0, 150)
ag = a_condicionado(C3, 0)                   #Campo cuando el qubit esta en g
ae = a_condicionado(C3, 1)                   #Campo cuando el qubit esta en e
chi = g**2/(wq - wr3)                        #Desplazamiento dispersivo
print(f"3) chi/2pi = {chi/(2*np.pi)*1e3:.2f} MHz")

#--- Conservacion de la norma ---
for k, C in enumerate((C1, C2, C3)):
    print(f"   experimento {k+1}: max |<Psi|Psi> - 1| = {np.max(abs(norma(C) - 1)):.1e}")

#Grafica 3: Pe(t) y <n>(t) en los tres experimentos
titulos = ["Resonante, $|e,0\\rangle$", "Resonante, $|e\\rangle|\\alpha\\rangle$",
           "Dispersivo"]
fig, ax = plt.subplots(2, 3, figsize=(6.3, 3.8), sharex="col")
for k, (t, C) in enumerate([(t1, C1), (t2, C2), (t3, C3)]):
    ax[0, k].plot(t, Pe(C), color="C3", lw=0.9)
    ax[1, k].plot(t, n_medio(C), color="C0", lw=0.9)
    ax[0, k].set_title(titulos[k])
    ax[0, k].set_ylim(-0.05, 1.05)
    ax[1, k].set_xlabel("$t$ (ns)")
ax[0, 0].plot(t1, np.cos(g*t1)**2, "k:", lw=1)   #Solucion analitica cos^2(gt)
ax[0, 0].set_ylabel("$P_e(t)$")
ax[1, 0].set_ylabel("$\\langle \\hat n(t)\\rangle$")
fig.tight_layout()
fig.savefig("fig3_Pe_n.png")

#Grafica 4: fase del modo bosonico segun el estado del transmon
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6))
ax[0].plot(t3, np.unwrap(np.angle(ag)), color="C0", label="qubit en $g$")
ax[0].plot(t3, np.unwrap(np.angle(ae)), color="C3", label="qubit en $e$")
ax[0].plot(t3, chi*t3, "k:", lw=1, label="$\\pm\\chi t$")
ax[0].plot(t3, -chi*t3, "k:", lw=1)
ax[0].set_xlabel("$t$ (ns)")
ax[0].set_ylabel("fase de $\\langle \\hat a\\rangle$ (rad)")
ax[0].legend()
ax[1].plot(ag.real, ag.imag, color="C0")
ax[1].plot(ae.real, ae.imag, color="C3")
ax[1].plot([2], [0], "ko", ms=3)
ax[1].set_aspect("equal")
ax[1].set_xlabel("Re $\\langle \\hat a\\rangle$")
ax[1].set_ylabel("Im $\\langle \\hat a\\rangle$")
fig.tight_layout()
fig.savefig("fig4_fase_dispersivo.png")

#Grafica 5: conservacion de la norma
fig, ax = plt.subplots(figsize=(3.6, 2.5))
for k, (t, C) in enumerate([(t1, C1), (t2, C2), (t3, C3)]):
    ax.semilogy(t[1:], abs(norma(C)[1:] - 1) + 1e-17, lw=0.9,
                label=f"experimento {k+1}")
ax.set_xlabel("$t$ (ns)")
ax.set_ylabel("$|\\langle\\Psi|\\Psi\\rangle - 1|$")
ax.legend()
fig.tight_layout()
fig.savefig("fig5_norma.png")


# ==============================================================
#  EXTENSION: DECOHERENCIA (ECUACION DE LINDBLAD)
# ==============================================================

#Tasas de perdida (valores ilustrativos; el taller no los fija)
kappa = 2*np.pi*0.002     #Perdida de fotones: kappa/2pi = 2 MHz
gamma1 = 2*np.pi*0.001    #Relajacion del qubit: gamma1/2pi = 1 MHz

A = np.kron(Iq, a)        #a en el espacio completo
L = np.kron(sm, If)       #sigma_- en el espacio completo


#Disipador D[L]rho = L rho L^+ - (1/2){L^+ L, rho}
def disipador(Lop, rho):
    LdL = Lop.conj().T @ Lop
    return Lop @ rho @ Lop.conj().T - 0.5*(LdL @ rho + rho @ LdL)


#Lado derecho de la ec. (5) del taller (con hbar = 1)
def lindblad(H, rho):
    return (-1j*(H @ rho - rho @ H)
            + kappa*disipador(A, rho) + gamma1*disipador(L, rho))


#RK4 para la matriz densidad; guarda solo Pe, <n> y la traza
def rk4_rho(H, rho0, tf, dt=0.01):
    pasos = int(round(tf/dt))
    t = np.linspace(0, tf, pasos + 1)
    pe, nm, tr = [], [], []
    rho = rho0.copy()
    for i in range(pasos + 1):
        d = np.real(np.diag(rho))                #Poblaciones
        pe.append(np.sum(d[nf:]))
        nm.append(d[:nf] @ n + d[nf:] @ n)
        tr.append(np.sum(d))
        if i == pasos:
            break
        k1 = lindblad(H, rho)
        k2 = lindblad(H, rho + dt/2*k1)
        k3 = lindblad(H, rho + dt/2*k2)
        k4 = lindblad(H, rho + dt*k3)
        rho = rho + dt/6*(k1 + 2*k2 + 2*k3 + k4)
    return t, np.array(pe), np.array(nm), np.array(tr)


#Experimento 1 con perdidas: rho(0) = |e,0><e,0|, t en [0, 150] ns
psi = np.kron(qe, vacio).astype(complex)
rho0 = np.outer(psi, psi.conj())
tL, peL, nL, trL = rk4_rho(H1, rho0, 150)
print("\nEXTENSION (Lindblad)")
print(f"   max |Tr(rho) - 1| = {np.max(abs(trL - 1)):.1e}")
print(f"   Pe + <n> en t = 150 ns: {peL[-1] + nL[-1]:.3f} (sin perdidas seria 1)")

#Grafica 6: oscilaciones de Rabi amortiguadas
envolvente = np.exp(-(kappa + gamma1)*tL/2)
fig, ax = plt.subplots(figsize=(6.3, 2.6))
ax.plot(tL, peL, color="C3", lw=0.9, label="$P_e(t)$")
ax.plot(tL, nL, color="C0", lw=0.9, label="$\\langle \\hat n(t)\\rangle$")
ax.plot(tL, envolvente, "k--", lw=1, label="$e^{-(\\kappa+\\gamma_1)t/2}$")
ax.set_xlabel("$t$ (ns)")
ax.legend(loc="upper right", ncol=3)
ax.set_ylim(-0.05, 1.15)
fig.tight_layout()
fig.savefig("fig6_lindblad.png")

plt.show()
