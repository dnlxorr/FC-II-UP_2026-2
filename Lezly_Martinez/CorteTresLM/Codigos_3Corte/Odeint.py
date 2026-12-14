"""
Desintegración radiactiva: solución con la librería odeint de Python

Problema
--------
Una muestra tiene inicialmente N0 = 1 000 000 núcleos de un isótopo radiactivo
con vida media de 8 días. ¿Cuántos núcleos quedan después de cierto tiempo?

La rapidez de desintegración es proporcional al número de núcleos presentes:

    dN/dt = -lambda N,      N(0) = N0

Datos:  N0 = 1e6 núcleos,  T_1/2 = 8 días
        constante de desintegración: lambda = ln(2) / T_1/2
        intervalo: t de 0 a 40 días

Solución exacta (para comparar):  N(t) = N0 e^(-lambda t)

Método
------
Se usa scipy.integrate.odeint, que recibe:
    - la función f(y, t) con el lado derecho de la EDO (primero y, luego t),
    - la condición inicial,
    - el arreglo de tiempos donde se quiere la solución.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# Parámetros
N0 = 1e6                      # núcleos iniciales
T_media = 8.0                 # vida media (días)
lam = np.log(2) / T_media     # constante de desintegración (1/día)

# Lado derecho de la EDO: dN/dt = f(N, t)
# (en odeint el orden de los argumentos es: primero la variable, luego el tiempo)
def f(N, t):
    return -lam * N

# Tiempos donde se quiere la solución
t = np.linspace(0, 40, 41)    # de 0 a 40 días, un punto por día

# Solución numérica con odeint
N = odeint(f, N0, t)
N = N[:, 0]                   # odeint devuelve una matriz de una columna

# Solución exacta
N_exacta = N0 * np.exp(-lam * t)

# Error absoluto
error = np.abs(N_exacta - N)

# Tabla de resultados (cada 8 días = una vida media)
print(f"{'t (días)':>9} {'odeint':>14} {'Exacta':>14} {'Error':>10}")
for i in range(0, len(t), 8):
    print(f"{t[i]:9.0f} {N[i]:14.2f} {N_exacta[i]:14.2f} {error[i]:10.4f}")

# Gráfica
plt.plot(t, N_exacta, 'k-', label='Exacta')
plt.plot(t, N, 'o', ms=4, label='odeint')
plt.xlabel('t (días)')
plt.ylabel('N (núcleos)')
plt.title('Desintegración radiactiva')
plt.legend()
plt.grid(True)
plt.show()