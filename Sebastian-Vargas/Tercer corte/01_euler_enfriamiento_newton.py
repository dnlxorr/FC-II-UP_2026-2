"""
Ejercicio 1 - Metodo de Euler
Una taza de cafe a 90 C se enfria en una habitacion a 20 C segun la
ley de enfriamiento de Newton:
    dT/dt = -k (T - Ta),   k = 0.1 1/min.
a) Resolver con Euler hasta t = 30 min y comparar con la solucion exacta
   T = Ta + (T0 - Ta) exp(-k t).
b) Verificar que el error global es proporcional a h (orden 1).
c) Ver que pasa si h > 2/k (inestabilidad numerica).
"""
import numpy as np
import matplotlib.pyplot as plt

#Parametros
k, Ta, T0 = 0.1, 20.0, 90.0
tf = 30.0

def f(T, t):
    return -k*(T - Ta)

def exacta(t):
    return Ta + (T0 - Ta)*np.exp(-k*t)

#Metodo de Euler
def euler(f, y0, t0, tf, h):
    n = int(round((tf - t0)/h))
    t = t0 + h*np.arange(n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        y[i+1] = y[i] + h*f(y[i], t[i])
    return t, y

#a) y b) Error en t = 30 min para varios pasos
print("   h (min)    T(30)      error     error anterior/error")
err_ant = None
for h in [2, 1, 0.5, 0.25, 0.125]:
    t, T = euler(f, T0, 0, tf, h)
    err = abs(T[-1] - exacta(tf))
    razon = "" if err_ant is None else f"{err_ant/err:.3f}"
    print(f"{h:8.3f}   {T[-1]:.5f}   {err:.2e}    {razon}")
    err_ant = err
print("Razon ~ 2 al dividir h entre 2 -> error proporcional a h")

#c) Inestabilidad: con h = 25 min el factor (1 - k h) = -1.5
t_mal, T_mal = euler(f, T0, 0, 150, 25)
print("\nCon h = 25 min:", np.round(T_mal, 1))

#Graficas
t, T = euler(f, T0, 0, tf, 2)
tt = np.linspace(0, tf, 200)
plt.plot(tt, exacta(tt), 'k', label="exacta")
plt.plot(t, T, 'o-', label="Euler h = 2 min")
plt.xlabel("t (min)")
plt.ylabel("T (C)")
plt.legend()
plt.show()
