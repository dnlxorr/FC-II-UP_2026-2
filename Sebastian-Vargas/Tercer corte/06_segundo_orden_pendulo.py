"""
Ejercicio 6 - Ecuaciones diferenciales de segundo orden
Pendulo simple no lineal (L = 1 m):
    d2(theta)/dt2 = -(g/L) sin(theta)
Se convierte en dos ecuaciones de primer orden con omega = d(theta)/dt.
a) Medir con RK4 el periodo para amplitudes de 10 a 170 grados.
b) Compararlo con el periodo exacto T = 4 sqrt(L/g) K(m), m = sin^2(theta0/2),
   donde K es la integral eliptica completa de primera especie,
   y con la aproximacion de angulos pequenos T0 = 2 pi sqrt(L/g).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ellipk

g, L = 9.81, 1.0

#Sistema: s = [theta, omega]
def f(s):
    theta, omega = s
    return np.array([omega, -g/L*np.sin(theta)])

def rk4(s, h):
    k1 = h*f(s)
    k2 = h*f(s + k1/2)
    k3 = h*f(s + k2/2)
    k4 = h*f(s + k3)
    return s + (k1 + 2*k2 + 2*k3 + k4)/6

#Periodo: omega pasa de negativa a positiva en medio periodo
def periodo(theta0, h=1e-3):
    s = np.array([theta0, 0.0])
    t = 0.0
    while True:
        s_nuevo = rk4(s, h)
        if s[1] < 0 and s_nuevo[1] >= 0:
            #interpolacion lineal del cruce por cero
            tc = t + h*(-s[1])/(s_nuevo[1] - s[1])
            return 2*tc
        s = s_nuevo
        t += h

T0 = 2*np.pi*np.sqrt(L/g)
print(f"Periodo de angulos pequenos T0 = {T0:.5f} s\n")
print("theta0    T (RK4)    T (exacto)   T/T0")
for grados in [10, 45, 90, 135, 170]:
    th0 = np.radians(grados)
    T_num = periodo(th0)
    T_ex = 4*np.sqrt(L/g)*ellipk(np.sin(th0/2)**2)
    print(f"{grados:5d}    {T_num:.6f}   {T_ex:.6f}    {T_ex/T0:.4f}")

#Grafica: forma de theta(t) para amplitud pequena y grande
h = 1e-3
n = 8000
t = h*np.arange(n)
for grados in [10, 170]:
    s = np.array([np.radians(grados), 0.0])
    th = np.zeros(n)
    for i in range(n):
        th[i] = s[0]
        s = rk4(s, h)
    plt.plot(t, th/np.radians(grados), label=f"{grados} grados (normalizado)")
plt.xlabel("t (s)")
plt.ylabel("theta/theta0")
plt.legend()
plt.show()
