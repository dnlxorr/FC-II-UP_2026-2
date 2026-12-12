"""
Ejercicio 10 - Problemas de eigenvalores
Ecuacion de Schrodinger estacionaria en 1D, en unidades hbar = m = w = 1:
    d2(psi)/dx2 = 2 (V(x) - E) psi
Solo para ciertos valores de E la funcion de onda se anula en los dos
extremos: esos E son los niveles de energia (eigenvalores).
Metodo: shooting. Se integra desde la izquierda y se busca E tal que
psi(xmax) = 0: primero un barrido en E para encerrar cada raiz entre dos
valores con signo opuesto, y luego biseccion dentro de ese intervalo.
a) Oscilador armonico V = x^2/2: hallar E0, E1, E2 y comparar con el
   exacto E_n = n + 1/2.
b) Oscilador anarmonico V = x^2/2 + 0.1 x^4: hallar los mismos niveles y
   compararlos con la teoria de perturbaciones a primer orden:
   E_n ~ n + 1/2 + (3 lam/4)(2n^2 + 2n + 1).
"""
import numpy as np
import matplotlib.pyplot as plt

xmax = 6.0             # la caja [-6, 6] hace de "infinito"
N = 1000
h = 2*xmax/N
x = -xmax + h*np.arange(N + 1)

#Estado s = [psi, dpsi/dx]
def f(s, x, E, lam):
    V = 0.5*x**2 + lam*x**4
    return np.array([s[1], 2*(V - E)*s[0]])

#Integra psi desde -xmax con psi = 0, psi' = 1
def resolver(E, lam):
    psi = np.zeros(N + 1)
    s = np.array([0.0, 1.0])
    for i in range(N):
        psi[i] = s[0]
        k1 = h*f(s, x[i], E, lam)
        k2 = h*f(s + k1/2, x[i] + h/2, E, lam)
        k3 = h*f(s + k2/2, x[i] + h/2, E, lam)
        k4 = h*f(s + k3, x[i] + h, E, lam)
        s = s + (k1 + 2*k2 + 2*k3 + k4)/6
    psi[N] = s[0]
    return psi

#Barrido: intervalos [E, E + dE] donde psi(xmax) cambia de signo
def barrido(lam, Emax=3.5, dE=0.05):
    Es = np.arange(0.03, Emax, dE)
    p = [resolver(E, lam)[-1] for E in Es]
    return [(Es[i], Es[i+1]) for i in range(len(Es) - 1) if p[i]*p[i+1] < 0]

#Biseccion dentro de un intervalo con cambio de signo
def biseccion(E1, E2, lam):
    p1 = resolver(E1, lam)[-1]
    while E2 - E1 > 1e-10:
        Em = (E1 + E2)/2
        pm = resolver(Em, lam)[-1]
        if p1*pm > 0:
            E1, p1 = Em, pm
        else:
            E2 = Em
    return (E1 + E2)/2

for lam in [0.0, 0.1]:
    print(f"\nlambda = {lam}")
    print(" n    E numerico     referencia")
    intervalos = barrido(lam)
    for n in range(3):
        Ep = n + 0.5 + 0.75*lam*(2*n**2 + 2*n + 1)   # exacto si lam = 0
        E = biseccion(*intervalos[n], lam)
        nota = "exacto" if lam == 0 else "perturbacion 1er orden"
        print(f" {n}    {E:.8f}    {Ep:.8f} ({nota})")
        #normalizar y graficar solo en |x| < 4: cerca de xmax la
        #solucion numerica diverge (el error en E se amplifica)
        psi = resolver(E, lam)
        dentro = abs(x) < 4
        psi = psi/np.sqrt(np.sum(psi[dentro]**2)*h)
        estilo = '-' if lam == 0 else '--'
        plt.plot(x[dentro], 0.5*psi[dentro] + E, estilo, label=f"n={n}, lam={lam}")

plt.plot(x, 0.5*x**2, 'k', lw=0.8)
plt.ylim(0, 4)
plt.xlim(-4, 4)
plt.xlabel("x")
plt.ylabel("psi/2 + E")
plt.legend(fontsize=7)
plt.show()
