"""
Lanzamiento vertical con arrastre: método de relajación (problema de frontera)

Problema
--------
Una partícula se lanza hacia arriba y debe regresar al suelo en T = 2 s.
¿Cuál es su trayectoria y qué velocidad inicial v0 se necesita?

    y'' = -g - k y',      y(0) = 0,   y(2) = 0

Datos:  g = 9.81 m/s^2,  k = 0.5 1/s

Método de relajación
--------------------
Se divide [0, T] en N puntos separados por h. Con diferencias finitas
centradas:

    y''  ≈ (y_{i+1} - 2 y_i + y_{i-1}) / h^2
    y'   ≈ (y_{i+1} - y_{i-1}) / (2h)

Sustituyendo en la ecuación y despejando y_i:

    y_i = 1/2 (y_{i+1} + y_{i-1}) + h^2/2 * [ g + k (y_{i+1} - y_{i-1}) / (2h) ]

Se empieza con y = 0 en todos los puntos (los extremos y_0 = y_N = 0 son las
condiciones de frontera y no cambian) y se aplica esa fórmula una y otra vez
hasta que el cambio máximo entre dos iteraciones sea menor que la tolerancia.
Al final, v0 = y'(0) se obtiene de la solución con una derivada de 3 puntos.

Solución exacta (para comparar):
    v0 = g T / (1 - e^(-k T)) - g / k
    y(t) = (v0 + g/k)/k * (1 - e^(-k t)) - g t / k
"""

import numpy as np
import matplotlib.pyplot as plt

# Parámetros
g = 9.81          # gravedad (m/s^2)
k = 0.5           # coeficiente de arrastre (1/s)
T = 2.0           # tiempo en que debe regresar al suelo (s)
N = 41            # puntos de la malla
tol = 1e-8        # tolerancia del cambio máximo entre iteraciones
max_iter = 100000 # máximo de iteraciones (por seguridad)

t = np.linspace(0, T, N)
h = T / (N - 1)

# Estimación inicial: y = 0 en todos los puntos (incluye y(0) = y(T) = 0)
y = np.zeros(N)

# Ciclo de relajación
iteraciones = 0
while iteraciones < max_iter:
    y_nuevo = y.copy()

    # Puntos interiores: fórmula de relajación
    y_nuevo[1:-1] = 0.5 * (y[2:] + y[:-2]) \
                    + 0.5 * h**2 * (g + k * (y[2:] - y[:-2]) / (2 * h))

    cambio = np.max(np.abs(y_nuevo - y))
    y = y_nuevo
    iteraciones += 1

    if cambio < tol:
        break

print(f"Iteraciones: {iteraciones}   (cambio máximo final: {cambio:.2e})")

# Velocidad inicial: derivada en t = 0 con fórmula de 3 puntos
v0 = (-3 * y[0] + 4 * y[1] - y[2]) / (2 * h)

# Solución exacta
v0_exacta = g * T / (1 - np.exp(-k * T)) - g / k
y_exacta = (v0_exacta + g / k) / k * (1 - np.exp(-k * t)) - g * t / k

error = np.abs(y_exacta - y)

print(f"\nv0 (relajación) = {v0:.4f} m/s")
print(f"v0 (exacta)     = {v0_exacta:.4f} m/s")
print(f"Sin arrastre sería g*T/2 = {g * T / 2:.4f} m/s\n")

# Tabla de resultados
print(f"{'t (s)':>6} {'Relajación':>11} {'Exacta':>9} {'Error':>10}")
for i in range(0, N, 5):
    print(f"{t[i]:6.2f} {y[i]:11.5f} {y_exacta[i]:9.5f} {error[i]:10.2e}")

# Gráfica
plt.plot(t, y_exacta, 'k-', label='Exacta')
plt.plot(t, y, 'o', ms=4, label='Relajación')
plt.axhline(0, color='gray', lw=0.8)
plt.xlabel('t (s)')
plt.ylabel('y (m)')
plt.title(f'Lanzamiento vertical con arrastre (v0 = {v0:.2f} m/s)')
plt.legend()
plt.grid(True)
plt.show()