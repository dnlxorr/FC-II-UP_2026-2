"""
Oscilador masa-resorte amortiguado: EDO de segundo orden con RK4

Problema
--------
Una masa m unida a un resorte de constante k se mueve dentro de un fluido que
le opone una fuerza de fricción proporcional a la velocidad (-c v).
¿Cómo cambia la posición x(t)?

Segunda ley de Newton:

    m x'' = -k x - c x'

Datos:  m = 1 kg,  k = 4 N/m,  c = 0.4 N s/m
        x(0) = 1 m,  v(0) = 0 m/s,  paso h = 0.1 s,  tf = 10 s

Paso clave: de segundo orden a sistema de primer orden
Se define la velocidad v = dx/dt. Entonces:

    dx/dt = v
    dv/dt = -(c/m) v - (k/m) x

Solución exacta (para comparar), caso subamortiguado:

    x(t) = e^(-g t) [ x0 cos(wd t) + (v0 + g x0)/wd sin(wd t) ]

    con  g = c/(2m),  w0 = sqrt(k/m),  wd = sqrt(w0^2 - g^2)

Método
------
RK4 sobre el vector u = [x, v]:

    k1 = f(u_n)
    k2 = f(u_n + h/2 * k1)
    k3 = f(u_n + h/2 * k2)
    k4 = f(u_n + h * k3)
    u_{n+1} = u_n + h/6 * (k1 + 2 k2 + 2 k3 + k4)
"""

import numpy as np
import matplotlib.pyplot as plt

# Parámetros
m = 1.0        # masa (kg)
k = 4.0        # constante del resorte (N/m)
c = 0.4        # coeficiente de amortiguamiento (N s/m)
x0 = 1.0       # posición inicial (m)
v0 = 0.0       # velocidad inicial (m/s)
h = 0.1        # paso (s)
tf = 10.0      # tiempo final (s)

# Número de pasos
N = int(round(tf / h))

# Lado derecho del sistema: u = [x, v]
def f(u):
    x, v = u
    return np.array([v, -(c / m) * v - (k / m) * x])

# Arreglos para guardar resultados
t = np.zeros(N + 1)
u = np.zeros((N + 1, 2))     # columna 0: x, columna 1: v

# Condiciones iniciales
u[0] = [x0, v0]

# Método RK4 para el sistema (x, v)
for n in range(N):
    k1 = f(u[n])
    k2 = f(u[n] + 0.5 * h * k1)
    k3 = f(u[n] + 0.5 * h * k2)
    k4 = f(u[n] + h * k3)
    u[n + 1] = u[n] + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    t[n + 1] = t[n] + h

x = u[:, 0]
v = u[:, 1]

# Solución exacta
gamma = c / (2 * m)
w0 = np.sqrt(k / m)
wd = np.sqrt(w0**2 - gamma**2)
x_exacta = np.exp(-gamma * t) * (x0 * np.cos(wd * t) + (v0 + gamma * x0) / wd * np.sin(wd * t))

# Error absoluto
error = np.abs(x_exacta - x)

# Tabla de resultados (cada 1 s)
print(f"{'t (s)':>6} {'x RK4':>10} {'x exacta':>10} {'Error':>10}")
for i in range(0, N + 1, 10):
    print(f"{t[i]:6.1f} {x[i]:10.5f} {x_exacta[i]:10.5f} {error[i]:10.2e}")

# Gráficas
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

# Posición en el tiempo
ax[0].plot(t, x_exacta, 'k-', label='Exacta')
ax[0].plot(t, x, 'o', ms=3, label='RK4')
ax[0].plot(t, np.exp(-gamma * t), 'r--', lw=0.8, label='Envolvente')
ax[0].plot(t, -np.exp(-gamma * t), 'r--', lw=0.8)
ax[0].set_xlabel('t (s)')
ax[0].set_ylabel('x (m)')
ax[0].set_title('Oscilador amortiguado')
ax[0].legend()
ax[0].grid(True)

# Espacio de fases (x, v)
ax[1].plot(x, v)
ax[1].set_xlabel('x (m)')
ax[1].set_ylabel('v (m/s)')
ax[1].set_title('Espacio de fases')
ax[1].grid(True)

plt.tight_layout()
plt.show()