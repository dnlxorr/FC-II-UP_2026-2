"""
Ejercicio 2 - Metodo de Runge-Kutta
Un paracaidista (m = 80 kg) cae con arrastre cuadratico:
    dv/dt = g - (k/m) v^2,   k = 0.25 kg/m,   v(0) = 0.
La solucion exacta es v = vt tanh(g t / vt), con vt = sqrt(m g / k).
a) Resolver hasta t = 10 s con Euler, RK2 y RK4.
b) Estimar el orden de cada metodo con p = log2(e(h)/e(h/2)).
"""
import numpy as np
import matplotlib.pyplot as plt

#Parametros
g, m, k = 9.81, 80.0, 0.25
vt = np.sqrt(m*g/k)
tf = 10.0

def f(v, t):
    return g - k/m*v**2

def exacta(t):
    return vt*np.tanh(g*t/vt)

#Un paso de cada metodo
def paso_euler(f, v, t, h):
    return v + h*f(v, t)

def paso_rk2(f, v, t, h):
    k1 = h*f(v, t)
    k2 = h*f(v + k1/2, t + h/2)
    return v + k2

def paso_rk4(f, v, t, h):
    k1 = h*f(v, t)
    k2 = h*f(v + k1/2, t + h/2)
    k3 = h*f(v + k2/2, t + h/2)
    k4 = h*f(v + k3, t + h)
    return v + (k1 + 2*k2 + 2*k3 + k4)/6

#Integrador general
def resolver(paso, h):
    n = int(round(tf/h))
    t = h*np.arange(n + 1)
    v = np.zeros(n + 1)
    for i in range(n):
        v[i+1] = paso(f, v[i], t[i], h)
    return t, v

print(f"Velocidad terminal: {vt:.2f} m/s = {vt*3.6:.0f} km/h")
print(f"v exacta en t = 10 s: {exacta(tf):.8f} m/s\n")

pasos = [1, 0.5, 0.25, 0.125]
for nombre, paso in [("Euler", paso_euler), ("RK2", paso_rk2), ("RK4", paso_rk4)]:
    errores = [abs(resolver(paso, h)[1][-1] - exacta(tf)) for h in pasos]
    ordenes = [np.log2(errores[i]/errores[i+1]) for i in range(len(pasos) - 1)]
    print(nombre)
    for h, e in zip(pasos, errores):
        print(f"   h = {h:5.3f}   error = {e:.3e}")
    print("   orden estimado:", np.round(ordenes, 2))

#Graficas
tt = np.linspace(0, tf, 200)
plt.plot(tt, exacta(tt), 'k', label="exacta")
for nombre, paso in [("Euler", paso_euler), ("RK4", paso_rk4)]:
    t, v = resolver(paso, 1.0)
    plt.plot(t, v, 'o--', label=nombre + " h = 1 s")
plt.xlabel("t (s)")
plt.ylabel("v (m/s)")
plt.legend()
plt.show()
