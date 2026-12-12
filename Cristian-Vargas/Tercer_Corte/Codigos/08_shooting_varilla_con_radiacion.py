"""
Ejercicio 8 - Valores de frontera: metodo de shooting (disparo)
En un satelite, una varilla de aluminio (k = 200 W/m K, diametro 2 cm,
L = 0.5 m, emisividad 0.9) une una pared a 400 K con otra a 300 K y
pierde calor por radiacion hacia el espacio (fondo ~ 0 K). En estado
estacionario:
    T'' = beta T^4,   beta = eps sigma P/(k A) = 4 eps sigma/(k d)
con T(0) = 400 K y T(L) = 300 K. Es no lineal y de frontera.
Metodo: adivinar la pendiente T'(0), integrar con RK4 y corregirla con
la secante hasta que T(L) = 300 K.
Comprobacion: comparar con scipy.integrate.solve_bvp.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp

#Parametros
k, d, L = 200.0, 0.02, 0.5
eps, sig = 0.9, 5.67e-8
beta = 4*eps*sig/(k*d)
TA, TB = 400.0, 300.0
Ac = np.pi*d**2/4

#Sistema: s = [T, dT/dx]
def f(s):
    T, dT = s
    return np.array([dT, beta*T**4])

N = 1000
h = L/N
x = h*np.arange(N + 1)

def perfil(pendiente):
    s = np.zeros((N + 1, 2))
    s[0] = [TA, pendiente]
    for i in range(N):
        k1 = h*f(s[i])
        k2 = h*f(s[i] + k1/2)
        k3 = h*f(s[i] + k2/2)
        k4 = h*f(s[i] + k3)
        s[i+1] = s[i] + (k1 + 2*k2 + 2*k3 + k4)/6
    return s

#Error en la frontera derecha
def F(pendiente):
    return perfil(pendiente)[-1, 0] - TB

#Metodo de la secante (empezando cerca de la pendiente lineal -200 K/m)
p1, p2 = -200.0, -400.0
F1, F2 = F(p1), F(p2)
while abs(p2 - p1) > 1e-10:
    p3 = p2 - F2*(p2 - p1)/(F2 - F1)
    p1, F1 = p2, F2
    p2, F2 = p3, F(p3)
s = perfil(p2)
T = s[:, 0]

#Comprobacion independiente con solve_bvp
def fun(x, y):
    return np.vstack([y[1], beta*y[0]**4])
def bc(ya, yb):
    return np.array([ya[0] - TA, yb[0] - TB])
xg = np.linspace(0, L, 50)
yg = np.vstack([TA + (TB - TA)*xg/L, np.full_like(xg, (TB - TA)/L)])
sol = solve_bvp(fun, bc, xg, yg, tol=1e-8)
print(f"T'(0) por shooting: {p2:.4f} K/m")
print(f"Diferencia max con solve_bvp: {np.max(abs(T - sol.sol(x)[0])):.1e} K")

#Balance de calor (positivo = fluye hacia +x)
Q0 = -k*Ac*s[0, 1]
QL = -k*Ac*s[-1, 1]
print(f"\nT en el centro: {T[N//2]:.1f} K (sin radiacion seria {(TA + TB)/2:.1f} K)")
print(f"Calor que sale de la pared caliente: {Q0:.3f} W")
print(f"Calor que llega a la pared fria:     {QL:.3f} W")
print(f"Radiado al espacio: {Q0 - QL:.3f} W")
print(f"Sin radiacion (perfil lineal) pasarian {k*Ac*(TA - TB)/L:.3f} W")

#Grafica
plt.plot(x, T, label="con radiacion")
plt.plot(x, TA + (TB - TA)*x/L, '--', label="sin radiacion")
plt.xlabel("x (m)")
plt.ylabel("T (K)")
plt.legend()
plt.show()
