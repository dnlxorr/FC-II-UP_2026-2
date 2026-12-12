"""
Ejercicio 7 - Solucion con paso variable (RK4 adaptativo)
Un cometa parecido al Halley tiene afelio Q = 35.1 UA y perihelio
q = 0.586 UA. Cerca del Sol se mueve muy rapido y lejos muy lento, asi
que un paso fijo desperdicia trabajo. Usando unidades UA y anos
(GM_sol = 4 pi^2):
a) Integrar una orbita completa con RK4 de paso adaptativo
   (metodo de doble paso: dos pasos de h contra uno de 2h).
b) Contar los pasos y comparar con un paso fijo igual al minimo usado.
c) Verificar la tercera ley de Kepler (P = a^1.5) y la energia.
"""
import numpy as np
import matplotlib.pyplot as plt

GM = 4*np.pi**2
Q, q = 35.1, 0.586
a = (Q + q)/2
P = a**1.5                            # periodo por Kepler (anos)
v_af = np.sqrt(GM*(2/Q - 1/a))        # vis-viva en el afelio

#Estado s = [x, y, vx, vy]
def f(s):
    x, y, vx, vy = s
    r3 = (x**2 + y**2)**1.5
    return np.array([vx, vy, -GM*x/r3, -GM*y/r3])

def rk4(s, h):
    k1 = h*f(s)
    k2 = h*f(s + k1/2)
    k3 = h*f(s + k2/2)
    k4 = h*f(s + k3)
    return s + (k1 + 2*k2 + 2*k3 + k4)/6

def energia(s):
    return 0.5*(s[2]**2 + s[3]**2) - GM/np.hypot(s[0], s[1])

#RK4 adaptativo
delta = 1e-6          # precision deseada (UA por ano)
s0 = np.array([Q, 0.0, 0.0, v_af])
s = s0.copy()
t, h = 0.0, 0.01
xs, ys, hs = [s[0]], [s[1]], []
rechazos = 0
while t < P - 1e-12:
    if t + 2*h > P:
        h = (P - t)/2                    # no pasarse del final
    s1 = rk4(rk4(s, h), h)               # dos pasos de h
    s2 = rk4(s, 2*h)                     # un paso de 2h
    err = np.hypot(s1[0] - s2[0], s1[1] - s2[1])/30
    rho = h*delta/err if err > 0 else 16.0
    if rho >= 1:                         # paso aceptado
        t += 2*h
        s = s1
        xs.append(s[0]); ys.append(s[1]); hs.append(h)
    else:
        rechazos += 1
    h = h*min(rho**0.25, 2.0)            # nuevo paso (crece maximo x2)

hs = np.array(hs)
print(f"Periodo de Kepler: {P:.3f} anos")
print(f"Pasos aceptados: {len(hs)}  (cada uno avanza 2h), rechazados: {rechazos}")
print(f"h minimo = {hs.min():.2e} ano = {hs.min()*365.25*24:.1f} h")
print(f"h maximo = {hs.max():.3f} ano")
print(f"Llamadas a RK4 en total (3 por intento): {3*(len(hs) + rechazos)}")
print(f"Con paso fijo h_min harian falta {P/hs.min():.0f} pasos de RK4")
print(f"\nDistancia final-inicial tras un periodo: {np.hypot(s[0] - Q, s[1]):.2e} UA")
print(f"Cambio relativo de energia: {abs(energia(s)/energia(s0) - 1):.2e}")

#Graficas
plt.subplot(1, 2, 1)
plt.plot(xs, ys, '.', ms=3)
plt.plot(0, 0, 'yo', ms=10)
plt.axis('equal')
plt.xlabel("x (UA)")
plt.ylabel("y (UA)")
plt.title("Cada punto = un paso")
plt.subplot(1, 2, 2)
r = np.hypot(xs[1:], ys[1:])
plt.loglog(r, hs, '.')
plt.xlabel("r (UA)")
plt.ylabel("h (anos)")
plt.tight_layout()
plt.show()
