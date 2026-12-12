"""
Ejercicio 10 - Problemas de eigenvalores
Una cadena uniforme de largo L = 1 m cuelga de un punto fijo y oscila
con pequenas amplitudes. Midiendo x hacia arriba desde el extremo libre,
la tension en x es proporcional al peso de lo que cuelga debajo (T ~ g x),
y los modos normales y(x) cos(w t) cumplen
    d/dx ( g x dy/dx ) = -w^2 y,
    y(0) finito (extremo libre),  y(L) = 0 (punto de suspension).
Solo ciertos w lo cumplen: son los eigenvalores.
Con p = g x y' queda el sistema
    y' = p/(g x),   p' = -w^2 y.
Cerca de x = 0: y ~ 1 - w^2 x/g,  p ~ -w^2 x  (para no dividir entre 0).
a) Hallar las tres primeras frecuencias por shooting (barrido + biseccion).
b) Compararlas con las exactas w_n = (j_n/2) sqrt(g/L), con j_n los
   ceros de la funcion de Bessel J0.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jn_zeros

g, L = 9.81, 1.0
N = 1000
x0 = 1e-6
h = (L - x0)/N
x = x0 + h*np.arange(N + 1)

def f(s, x, w):
    y, p = s
    return np.array([p/(g*x), -w**2*y])

#Integra desde el extremo libre hasta el punto de suspension
def resolver(w):
    s = np.array([1 - w**2*x0/g, -w**2*x0])
    y = np.zeros(N + 1)
    for i in range(N):
        y[i] = s[0]
        k1 = h*f(s, x[i], w)
        k2 = h*f(s + k1/2, x[i] + h/2, w)
        k3 = h*f(s + k2/2, x[i] + h/2, w)
        k4 = h*f(s + k3, x[i] + h, w)
        s = s + (k1 + 2*k2 + 2*k3 + k4)/6
    y[N] = s[0]
    return y

#Barrido: buscar cambios de signo de y(L)
ws = np.arange(0.5, 15, 0.25)
yL = [resolver(w)[-1] for w in ws]
intervalos = [(ws[i], ws[i+1]) for i in range(len(ws) - 1) if yL[i]*yL[i+1] < 0]

#Biseccion en cada intervalo
def biseccion(w1, w2):
    y1 = resolver(w1)[-1]
    while w2 - w1 > 1e-10:
        wm = (w1 + w2)/2
        ym = resolver(wm)[-1]
        if y1*ym > 0:
            w1, y1 = wm, ym
        else:
            w2 = wm
    return (w1 + w2)/2

exactas = jn_zeros(0, 3)/2*np.sqrt(g/L)
print(" n    w numerica   w exacta    f (Hz)")
for n in range(3):
    w = biseccion(*intervalos[n])
    print(f" {n+1}    {w:.6f}    {exactas[n]:.6f}   {w/(2*np.pi):.4f}")
    y = resolver(w)
    plt.plot(y/np.max(abs(y)) + 2.5*n, x, label=f"modo {n+1}")

print(f"\nRazones w2/w1 = {exactas[1]/exactas[0]:.4f}, w3/w1 = {exactas[2]/exactas[0]:.4f}")
print("(no son enteras: los armonicos de una cadena no son multiplos)")

#Grafica: la cadena cuelga desde x = L
plt.xlabel("desplazamiento (escalado)")
plt.ylabel("x desde el extremo libre (m)")
plt.legend()
plt.show()
