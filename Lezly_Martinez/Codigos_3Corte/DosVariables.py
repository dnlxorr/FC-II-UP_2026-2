"""
Oscilador masa-resorte: método de Euler para un sistema de dos variables

Problema
--------
Una masa m unida a un resorte de constante k (sin fricción).
Ley de Hooke + segunda ley de Newton:

    m x'' = -k x

Datos:  m = 1 kg,  k = 1 N/m  =>  w = sqrt(k/m) = 1 rad/s
        x(0) = 1 m,  v(0) = 0 m/s,  paso h = 0.1 s,  tf = 10 s

Paso clave: de segundo orden a sistema de primer orden
Se define la velocidad v = dx/dt. Entonces:

    dx/dt = v
    dv/dt = a(t, x) = -(k/m) x

Método
------
Euler aplicado a las dos variables al mismo tiempo:

    x_{n+1} = x_n + h * v_n
    v_{n+1} = v_n + h * a(x_n)

Solución exacta (para comparar):  x(t) = cos(t),  v(t) = -sin(t)
"""

import numpy as np
import matplotlib.pyplot as plt

# Parámetros
m = 1.0        # masa (kg)
k = 1.0        # constante del resorte (N/m)
x0 = 1.0       # posición inicial (m)
v0 = 0.0       # velocidad inicial (m/s)
h = 0.1        # paso (s)
tf = 10.0      # tiempo final (s)

# Número de pasos
N = int(tf / h)

# Arreglos para guardar resultados
t = np.zeros(N + 1)
x = np.zeros(N + 1)
v = np.zeros(N + 1)

# Condiciones iniciales
t[0] = 0.0
x[0] = x0
v[0] = v0

# Aceleración: a = -(k/m) x
def aceleracion(x):
    return -(k / m) * x

# Método de Euler para el sistema (x, v)
for n in range(N):
    x[n + 1] = x[n] + h * v[n]                # dx/dt = v
    v[n + 1] = v[n] + h * aceleracion(x[n])   # dv/dt = -(k/m) x
    t[n + 1] = t[n] + h

# Solución exacta
w = np.sqrt(k / m)
x_exacta = np.cos(w * t)
v_exacta = -w * np.sin(w * t)

# Tabla de resultados (cada 1 s)
print(f"{'t':>5} {'x Euler':>10} {'x exacta':>10} {'v Euler':>10} {'v exacta':>10}")
for i in range(0, N + 1, 10):
    print(f"{t[i]:5.1f} {x[i]:10.4f} {x_exacta[i]:10.4f} {v[i]:10.4f} {v_exacta[i]:10.4f}")

# Gráficas
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

# Posición y velocidad en el tiempo
ax[0].plot(t, x, 'o--', ms=3, label='x Euler')
ax[0].plot(t, x_exacta, '-', label='x exacta')
ax[0].plot(t, v, 's--', ms=3, label='v Euler')
ax[0].plot(t, v_exacta, '-', label='v exacta')
ax[0].set_xlabel('t (s)')
ax[0].set_ylabel('x (m), v (m/s)')
ax[0].set_title('Oscilador masa-resorte')
ax[0].legend()
ax[0].grid(True)

# Espacio de fases (x, v)
ax[1].plot(x, v, label='Euler')
ax[1].plot(x_exacta, v_exacta, label='Exacta')
ax[1].set_xlabel('x (m)')
ax[1].set_ylabel('v (m/s)')
ax[1].set_title('Espacio de fases')
ax[1].set_aspect('equal')
ax[1].legend()
ax[1].grid(True)

plt.tight_layout()
plt.show()