"""
Ejercicio 8 - Valores de frontera: metodo de shooting (disparo)
Se lanza verticalmente una pelota de tenis (m = 57 g) que sufre
arrastre cuadratico:
    d2y/dt2 = -g - (k/m) v|v|,   k/m = 0.0204 1/m.
Debe volver a la mano (y = 0) exactamente en t1 = 4 s.
Es un problema de frontera: y(0) = 0, y(t1) = 0. No se conoce v0.
Metodo: adivinar v0, integrar con RK4 y corregir v0 con el metodo de
la secante hasta que y(t1) = 0.
Comparar con el caso sin aire, donde v0 = g t1/2.
"""
import numpy as np
import matplotlib.pyplot as plt

g, km, t1 = 9.81, 0.0204, 4.0
n = 4000
h = t1/n

#Estado s = [y, v]; el arrastre siempre se opone a v
def f(s):
    y, v = s
    return np.array([v, -g - km*v*abs(v)])

def rk4(s, h):
    k1 = h*f(s)
    k2 = h*f(s + k1/2)
    k3 = h*f(s + k2/2)
    k4 = h*f(s + k3)
    return s + (k1 + 2*k2 + 2*k3 + k4)/6

#Trayectoria completa para un v0 dado
def trayectoria(v0):
    s = np.zeros((n + 1, 2))
    s[0] = [0.0, v0]
    for i in range(n):
        s[i+1] = rk4(s[i], h)
    return s

#Funcion cuyo cero buscamos: altura en t1
def F(v0):
    return trayectoria(v0)[-1, 0]

#Metodo de la secante
va, vb = 15.0, 25.0
Fa, Fb = F(va), F(vb)
it = 0
while abs(vb - va) > 1e-9:
    vc = vb - Fb*(vb - va)/(Fb - Fa)
    va, Fa = vb, Fb
    vb, Fb = vc, F(vc)
    it += 1
v0 = vb

#Analisis de la trayectoria encontrada
s = trayectoria(v0)
t = h*np.arange(n + 1)
i_max = np.argmax(s[:, 0])
print(f"Iteraciones de la secante: {it}")
print(f"v0 con aire:  {v0:.6f} m/s   (y(t1) = {s[-1, 0]:.1e} m)")
print(f"v0 sin aire:  {g*t1/2:.6f} m/s")
print(f"Altura maxima con aire: {s[i_max, 0]:.2f} m   sin aire: {g*t1**2/8:.2f} m")
print(f"Tiempo de subida: {t[i_max]:.3f} s   de bajada: {t1 - t[i_max]:.3f} s")
print(f"Velocidad al volver: {abs(s[-1, 1]):.2f} m/s (salio a {v0:.2f} m/s)")

#Grafica
plt.plot(t, s[:, 0], label="con aire")
plt.plot(t, g*t1/2*t - g*t**2/2, '--', label="sin aire")
plt.xlabel("t (s)")
plt.ylabel("y (m)")
plt.legend()
plt.show()
