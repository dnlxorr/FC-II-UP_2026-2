"""
Ejercicio 5 - Solucion con mas de una variable
Ecuaciones de Lorenz (1963), un modelo simplificado de conveccion en la
atmosfera:
    dx/dt = sigma (y - x)
    dy/dt = x (rho - z) - y
    dz/dt = x y - b z
con sigma = 10, rho = 28, b = 8/3.
a) Resolver con RK4 vectorial (las tres variables a la vez).
b) Dibujar el atractor (z contra x).
c) Medir el exponente de Lyapunov lambda: dos trayectorias que empiezan
   a 1e-8 se separan como d0 exp(lambda t). Para que la distancia no se
   sature, cada cierto tiempo se mide cuanto crecio y se vuelve a
   acercar la segunda trayectoria a d0 (metodo de renormalizacion).
"""
import numpy as np
import matplotlib.pyplot as plt

#Parametros
sigma, rho, b = 10.0, 28.0, 8/3

#Lado derecho: recibe y devuelve un vector
def f(s):
    x, y, z = s
    return np.array([sigma*(y - x), x*(rho - z) - y, x*y - b*z])

#RK4 para vectores (igual que para una variable)
def rk4(s, h):
    k1 = h*f(s)
    k2 = h*f(s + k1/2)
    k3 = h*f(s + k2/2)
    k4 = h*f(s + k3)
    return s + (k1 + 2*k2 + 2*k3 + k4)/6

h = 0.01

#a) y b) Trayectoria para dibujar el atractor
n = 5000
tray = np.zeros((n, 3))
s = np.array([0.0, 1.0, 0.0])
for i in range(n):
    tray[i] = s
    s = rk4(s, h)

#c) Exponente de Lyapunov
#Transitorio: s ya esta sobre el atractor despues de t = 50
d0 = 1e-8
sa = s.copy()
sb = s + [d0, 0, 0]
cada = 100                  # renormalizar cada 100 pasos (t = 1)
pasos = 30000               # tiempo total t = 300
suma = 0.0
tiempos, estimado = [], []
for i in range(1, pasos + 1):
    sa = rk4(sa, h)
    sb = rk4(sb, h)
    if i % cada == 0:
        d = np.linalg.norm(sb - sa)
        suma += np.log(d/d0)                # cuanto crecio en este tramo
        sb = sa + (sb - sa)*d0/d            # volver a separar d0
        tiempos.append(i*h)
        estimado.append(suma/(i*h))

lam = estimado[-1]
print(f"Exponente de Lyapunov estimado: {lam:.3f}")
print("Valor de referencia en la literatura: ~0.906")
print(f"Una incertidumbre se multiplica por e cada {1/lam:.2f} unidades de tiempo")
print(f"De 1e-8 a tamano 10 tarda unas {np.log(10/1e-8)/lam:.0f} unidades de tiempo")

#Graficas
plt.subplot(1, 2, 1)
plt.plot(tray[:, 0], tray[:, 2], lw=0.5)
plt.xlabel("x")
plt.ylabel("z")
plt.title("Atractor de Lorenz")
plt.subplot(1, 2, 2)
plt.plot(tiempos, estimado)
plt.axhline(0.906, color='r', ls='--')
plt.xlabel("t")
plt.ylabel("lambda estimado")
plt.tight_layout()
plt.show()
