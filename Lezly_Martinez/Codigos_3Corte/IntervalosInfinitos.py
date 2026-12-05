"""
Caída con arrastre lineal sobre un intervalo infinito: RK4 con cambio de variable

Problema
--------
Un cuerpo de masa m se suelta desde el reposo y cae con resistencia del aire
proporcional a su velocidad. ¿Cómo cambia su velocidad v(t) y a qué valor
tiende cuando t -> infinito?

    dv/dt = g - (k/m) v,      v(0) = 0

Datos:  g = 9.81 m/s^2,  k/m = 0.5 1/s

Solución exacta (para comparar):
    v(t) = vt (1 - e^(-(k/m) t)),    con velocidad terminal vt = g / (k/m)

Intervalo infinito
------------------
El tiempo va de 0 a infinito, y RK4 necesita un intervalo finito. Se usa el
cambio de variable:

    t = s / (1 - s),     s en [0, 1)      (s = 0 -> t = 0,  s -> 1 -> t -> infinito)

Por la regla de la cadena:

    dv/ds = (dv/dt)(dt/ds) = f(t(s), v) / (1 - s)^2

Método
------
RK4 en la variable s, desde s = 0 hasta s = 0.95 (equivale a t = 19 s).
No se llega a s = 1 porque ahí t es infinito y la ecuación se divide entre cero.
Tampoco conviene acercarse mucho: el factor 1/(1-s)^2 crece y obliga a usar
pasos pequeños para que RK4 siga siendo estable.
"""

import numpy as np
import matplotlib.pyplot as plt

# Parámetros
g = 9.81         # gravedad (m/s^2)
k_m = 0.5        # k/m (1/s)
v0 = 0.0         # velocidad inicial (m/s)
s_final = 0.95   # s final (t = 19 s)
N = 300          # número de pasos en s
h = s_final / N  # paso en s

vt = g / k_m     # velocidad terminal (m/s)

# EDO original: dv/dt = f(t, v)
def f(t, v):
    return g - k_m * v

# EDO transformada: dv/ds = f(t(s), v) / (1 - s)^2
def F(s, v):
    t = s / (1 - s)
    return f(t, v) / (1 - s)**2

# Arreglos para guardar resultados
s = np.zeros(N + 1)
v = np.zeros(N + 1)
v[0] = v0

# Método RK4 en la variable s
for n in range(N):
    k1 = F(s[n], v[n])
    k2 = F(s[n] + h / 2, v[n] + h / 2 * k1)
    k3 = F(s[n] + h / 2, v[n] + h / 2 * k2)
    k4 = F(s[n] + h, v[n] + h * k3)
    v[n + 1] = v[n] + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    s[n + 1] = s[n] + h

# Regresar a la variable original t
t = s / (1 - s)

# Solución exacta
v_exacta = vt * (1 - np.exp(-k_m * t))
error = np.abs(v_exacta - v)

# Tabla de resultados
print(f"Velocidad terminal vt = g/(k/m) = {vt:.4f} m/s\n")
print(f"{'s':>6} {'t (s)':>8} {'RK4':>10} {'Exacta':>10} {'Error':>10}")
for i in range(0, N + 1, 30):
    print(f"{s[i]:6.3f} {t[i]:8.3f} {v[i]:10.4f} {v_exacta[i]:10.4f} {error[i]:10.2e}")

# Gráficas
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

# En la variable original t
ax[0].plot(t, v_exacta, 'k-', label='Exacta')
ax[0].plot(t, v, 'o', ms=3, label='RK4')
ax[0].axhline(vt, color='r', ls='--', label='Velocidad terminal')
ax[0].set_xlabel('t (s)')
ax[0].set_ylabel('v (m/s)')
ax[0].set_title('Caída con arrastre')
ax[0].legend()
ax[0].grid(True)

# En la variable transformada s
ax[1].plot(s, v, 'o-', ms=3)
ax[1].axhline(vt, color='r', ls='--')
ax[1].set_xlabel('s')
ax[1].set_ylabel('v (m/s)')
ax[1].set_title('Intervalo finito [0, 1)')
ax[1].grid(True)

plt.tight_layout()
plt.show()