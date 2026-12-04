"""
Lanzamiento vertical con arrastre: método de disparo (shooting)

Problema
--------
Una partícula se lanza hacia arriba y debe regresar al suelo en T = 2 s.
¿Qué velocidad inicial v0 se necesita?

Ecuación diferencial (problema de valores en la frontera):

    y'' = -g - k y',      y(0) = 0,   y(2) = 0

con g = 9.81 m/s^2 y k = 0.5 1/s.

Incógnita: s = y'(0) = v0.

Método
------
Se transforma el problema de frontera en uno de valor inicial dependiente de s
("disparo") y se busca la raíz de

    F(s) = y(T; s) - beta,    con beta = y(2) = 0

- Integración de la EDO: Runge-Kutta 4 (implementado a mano).
- Búsqueda de la raíz de F(s): método de la secante (implementado a mano).

Como el problema es lineal, F(s) es una recta, así que con los dos primeros
disparos (s = 0 y s = 10, con F(0) ≈ -14.44 y F(10) ≈ -1.79) la secante
converge casi de inmediato a v0 ≈ 11.42 m/s (sin arrastre sería g*T/2 = 9.81 m/s).
"""

import numpy as np
import matplotlib.pyplot as plt

# Parámetros
g = 9.81      # gravedad (m/s^2)
k = 0.5       # coeficiente de arrastre (1/s)
T = 2.0       # tiempo en que debe regresar al suelo (s)
N = 200       # número de pasos de integración
h = T / N     # tamaño de paso

# Sistema de primer orden: u = [y, v], con v = y'
#   y' = v
#   v' = -g - k v
def f(u):
    y, v = u
    return np.array([v, -g - k * v])

# Problema de valor inicial resuelto con RK4 (dado s = y'(0))
def disparo(s):
    u = np.array([0.0, s])        # y(0) = 0, y'(0) = s
    ys = [u[0]]
    for _ in range(N):
        k1 = f(u)
        k2 = f(u + 0.5 * h * k1)
        k3 = f(u + 0.5 * h * k2)
        k4 = f(u + h * k3)
        u = u + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        ys.append(u[0])
    return np.array(ys)

# F(s) = y(T; s) - beta, con beta = y(2) = 0
def F(s):
    return disparo(s)[-1] - 0.0

# Método de la secante
s0, s1 = 0.0, 10.0      # los dos primeros "disparos"
tol = 1e-10
for i in range(50):
    F0, F1 = F(s0), F(s1)
    print(f"Iter {i}: s = {s1:.6f},  F(s) = {F1:.6e}")
    if abs(F1) < tol:
        break
    s2 = s1 - F1 * (s1 - s0) / (F1 - F0)   # fórmula de la secante
    s0, s1 = s1, s2

v0 = s1
print(f"\nVelocidad inicial v0 = {v0:.4f} m/s")
print(f"Sin arrastre sería g*T/2 = {g * T / 2:.4f} m/s")

# Gráfica de la trayectoria final
t = np.linspace(0, T, N + 1)
y = disparo(v0)
plt.plot(t, y)
plt.axhline