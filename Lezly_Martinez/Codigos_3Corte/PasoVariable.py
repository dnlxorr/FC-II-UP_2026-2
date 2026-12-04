"""
Péndulo simple con ángulo grande: RK4 con paso variable (EDO de segundo orden)

Problema
--------
Un péndulo de longitud L = 1 m se suelta desde el reposo con un ángulo
inicial de 170°. Se quiere conocer theta(t) y comprobar que la energía se
conserva.

    theta'' = -(g/L) sin(theta)

Datos:  g = 9.81 m/s^2,  L = 1 m
        theta(0) = 170° (en radianes),  omega(0) = 0 rad/s
        tf = 10 s,  tolerancia por paso tol = 1e-8

Paso clave: de segundo orden a sistema de primer orden
Se define la velocidad angular omega = dtheta/dt. Entonces:

    dtheta/dt = omega
    domega/dt = -(g/L) sin(theta)

Control de la solución
----------------------
Energía por unidad de masa (debe ser constante):

    E = 1/2 L^2 omega^2 + g L (1 - cos(theta))

Método
------
RK4 con paso doble sobre el vector u = [theta, omega]:
  1. Un paso completo de tamaño h             -> u1
  2. Dos pasos de tamaño h/2                  -> u2
  3. Error estimado = máximo de |u2 - u1| entre las dos componentes
  4. Si error <= tol: se acepta el paso (u = u2); si no, se rechaza y se repite.
  5. Nuevo paso:  h_nuevo = h * 0.9 * (tol / error)^(1/5)
     (limitado a un factor entre 0.2 y 2)

Al final se compara con RK4 de paso fijo usando el mismo número de pasos.
"""

import numpy as np
import matplotlib.pyplot as plt

# Parámetros
g = 9.81                     # gravedad (m/s^2)
L = 1.0                      # longitud del péndulo (m)
theta0 = np.radians(170)     # ángulo inicial (rad)
omega0 = 0.0                 # velocidad angular inicial (rad/s)
tf = 10.0                    # tiempo final (s)
tol = 1e-8                   # tolerancia del error por paso
h = 0.1                      # paso inicial (s)

# Lado derecho del sistema: u = [theta, omega]
def f(u):
    theta, omega = u
    return np.array([omega, -(g / L) * np.sin(theta)])

# Un paso de RK4 para el sistema
def paso_rk4(u, h):
    k1 = f(u)
    k2 = f(u + 0.5 * h * k1)
    k3 = f(u + 0.5 * h * k2)
    k4 = f(u + h * k3)
    return u + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

# Energía por unidad de masa
def energia(u):
    theta, omega = u
    return 0.5 * L**2 * omega**2 + g * L * (1 - np.cos(theta))

# Listas para guardar resultados (no se sabe cuántos pasos habrá)
t_lista = [0.0]
u_lista = [np.array([theta0, omega0])]
h_lista = []
rechazados = 0

t = 0.0
u = np.array([theta0, omega0])

# Ciclo con paso variable
while t < tf - 1e-12:
    h = min(h, tf - t)                          # no pasarse de tf

    u1 = paso_rk4(u, h)                         # un paso de tamaño h
    u2 = paso_rk4(paso_rk4(u, h / 2), h / 2)    # dos pasos de tamaño h/2

    error = np.max(np.abs(u2 - u1))             # error estimado (theta y omega)

    if error <= tol:                            # paso aceptado
        t = t + h
        u = u2
        t_lista.append(t)
        u_lista.append(u)
        h_lista.append(h)
    else:                                       # paso rechazado
        rechazados += 1

    # Nuevo tamaño de paso
    if error > 0:
        factor = 0.9 * (tol / error) ** 0.2
    else:
        factor = 2.0
    h = h * min(2.0, max(0.2, factor))

t_arr = np.array(t_lista)
u_arr = np.array(u_lista)
E_var = np.array([energia(ui) for ui in u_arr])
E0 = E_var[0]

# RK4 de paso fijo con el mismo número de pasos (para comparar)
N_fijo = len(h_lista)
h_fijo = tf / N_fijo
u = np.array([theta0, omega0])
t_fijo = np.linspace(0, tf, N_fijo + 1)
E_fijo = [energia(u)]
for n in range(N_fijo):
    u = paso_rk4(u, h_fijo)
    E_fijo.append(energia(u))
E_fijo = np.array(E_fijo)

# Resultados
print(f"Pasos aceptados:  {len(h_lista)}")
print(f"Pasos rechazados: {rechazados}")
print(f"Paso más grande:  {max(h_lista):.4f} s")
print(f"Paso más pequeño: {min(h_lista):.4f} s")
print(f"Error máx. de energía, paso variable: {np.max(np.abs(E_var - E0)):.2e}")
print(f"Error máx. de energía, paso fijo:     {np.max(np.abs(E_fijo - E0)):.2e}\n")

print(f"{'t (s)':>7} {'theta (°)':>10} {'omega':>9} {'h usado':>9}")
for i in range(0, len(h_lista), 50):
    print(f"{t_arr[i]:7.3f} {np.degrees(u_arr[i, 0]):10.3f} {u_arr[i, 1]:9.4f} {h_lista[i]:9.4f}")

# Gráficas
fig, ax = plt.subplots(1, 3, figsize=(15, 4))

ax[0].plot(t_arr, np.degrees(u_arr[:, 0]), '.-', ms=3)
ax[0].set_xlabel('t (s)')
ax[0].set_ylabel('theta (grados)')
ax[0].set_title('Péndulo simple (170°)')
ax[0].grid(True)

ax[1].plot(t_arr[1:], h_lista)
ax[1].set_xlabel('t (s)')
ax[1].set_ylabel('tamaño del paso h (s)')
ax[1].set_title('Paso usado en cada instante')
ax[1].grid(True)

ax[2].semilogy(t_fijo, np.abs(E_fijo - E0) + 1e-18, label='Paso fijo')
ax[2].semilogy(t_arr, np.abs(E_var - E0) + 1e-18, label='Paso variable')
ax[2].set_xlabel('t (s)')
ax[2].set_ylabel('|E - E0|')
ax[2].set_title('Error en la energía')
ax[2].legend()
ax[2].grid(True)

plt.tight_layout()
plt.show()