"""
Descarga de un condensador en un circuito RC: método de Runge-Kutta de 4to orden (RK4)

Problema
--------
Un condensador de capacitancia C = 1 mF, cargado inicialmente a V0 = 10 V,
se descarga a través de una resistencia R = 1 kOhm. ¿Cómo cambia el voltaje
V(t) en el condensador?

Ley de Kirchhoff para el circuito:

    dV/dt = -V / (R C),      V(0) = 10 V

Datos:  R = 1000 Ohm,  C = 0.001 F  =>  tau = R C = 1 s
        paso h = 0.5 s,  tf = 5 s

Solución exacta (para comparar):  V(t) = V0 e^(-t / tau)

Método
------
RK4 para una sola variable, con f(t, V) = -V / (R C):

    k1 = f(t_n, V_n)
    k2 = f(t_n + h/2, V_n + h/2 * k1)
    k3 = f(t_n + h/2, V_n + h/2 * k2)
    k4 = f(t_n + h,   V_n + h * k3)
    V_{n+1} = V_n + h/6 * (k1 + 2 k2 + 2 k3 + k4)

También se calcula Euler con el mismo paso para ver la mejora de RK4.
"""

import numpy as np
import matplotlib.pyplot as plt

# Parámetros
R = 1000.0     # resistencia (Ohm)
C = 0.001      # capacitancia (F)
V0 = 10.0      # voltaje inicial (V)
h = 0.5        # paso (s)
tf = 5.0       # tiempo final (s)

# Número de pasos
N = int(tf / h)

# Lado derecho de la EDO: dV/dt = f(t, V)
def f(t, V):
    return -V / (R * C)

# Arreglos para guardar resultados
t = np.zeros(N + 1)
V_euler = np.zeros(N + 1)
V_rk4 = np.zeros(N + 1)

# Condiciones iniciales
V_euler[0] = V0
V_rk4[0] = V0

# Ciclo principal
for n in range(N):
    # Euler
    V_euler[n + 1] = V_euler[n] + h * f(t[n], V_euler[n])

    # RK4
    k1 = f(t[n], V_rk4[n])
    k2 = f(t[n] + h / 2, V_rk4[n] + h / 2 * k1)
    k3 = f(t[n] + h / 2, V_rk4[n] + h / 2 * k2)
    k4 = f(t[n] + h, V_rk4[n] + h * k3)
    V_rk4[n + 1] = V_rk4[n] + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    t[n + 1] = t[n] + h

# Solución exacta
V_exacta = V0 * np.exp(-t / (R * C))

# Errores absolutos
err_euler = np.abs(V_exacta - V_euler)
err_rk4 = np.abs(V_exacta - V_rk4)

# Tabla de resultados
print(f"{'t (s)':>6} {'Euler':>9} {'RK4':>9} {'Exacta':>9} {'Err Euler':>10} {'Err RK4':>10}")
for i in range(N + 1):
    print(f"{t[i]:6.1f} {V_euler[i]:9.4f} {V_rk4[i]:9.4f} {V_exacta[i]:9.4f} "
          f"{err_euler[i]:10.5f} {err_rk4[i]:10.6f}")

# Gráfica
plt.plot(t, V_exacta, 'k-', label='Exacta')
plt.plot(t, V_euler, 's--', label='Euler')
plt.plot(t, V_rk4, 'o--', label='RK4')
plt.xlabel('t (s)')
plt.ylabel('V (V)')
plt.title('Descarga de un condensador RC')
plt.legend()
plt.grid(True)
plt.show()