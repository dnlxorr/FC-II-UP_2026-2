"""
Ejercicio 3 - Solucion sobre intervalos infinitos
Un proyectil (m = 10 t, area 1 m^2, Cd = 0.2) se dispara verticalmente
desde la superficie terrestre a v0 = 15 km/s, sin motor (idea de Julio
Verne). Su velocidad como funcion de la distancia r al centro cumple
    dv/dr = -GM/(r^2 v) - beta exp(-(r - R)/H) v,
con atmosfera exponencial (H = 8 km) y beta = rho0 Cd A/(2 m).
Hallar la velocidad final v(r -> infinito), con y sin aire.
Truco: el cambio de variable r = R/(1 - z) lleva r en [R, inf) a
z en [0, 1), un intervalo finito que RK4 puede recorrer.
Sin aire existe solucion exacta: v_inf = sqrt(v0^2 - 2GM/R).
"""
import numpy as np
import matplotlib.pyplot as plt

#Parametros
GM = 3.986e14      # m^3/s^2
R = 6.371e6        # m
v0 = 15e3          # m/s
rho0, H = 1.2, 8000.0
Cd, A, m = 0.2, 1.0, 1e4
beta = rho0*Cd*A/(2*m)

#Lado derecho en la variable z: dv/dz = (dv/dr)(dr/dz)
def f(v, z, aire):
    if z >= 1.0:
        return -GM/(R*v)          # limite exacto cuando r -> infinito
    r = R/(1 - z)
    dvdr = -GM/(r**2*v)
    if aire:
        dvdr -= beta*np.exp(-(r - R)/H)*v
    return dvdr*R/(1 - z)**2      # dr/dz = R/(1-z)^2

#RK4 de z = 0 a z = 1
def rk4(aire, N):
    h = 1.0/N
    z = h*np.arange(N + 1)
    v = np.zeros(N + 1)
    v[0] = v0
    for i in range(N):
        k1 = h*f(v[i], z[i], aire)
        k2 = h*f(v[i] + k1/2, z[i] + h/2, aire)
        k3 = h*f(v[i] + k2/2, z[i] + h/2, aire)
        k4 = h*f(v[i] + k3, z[i] + h, aire)
        v[i+1] = v[i] + (k1 + 2*k2 + 2*k3 + k4)/6
        if v[i+1] <= 0:
            print("El proyectil no escapa: se detiene y cae")
            return z[:i+2], v[:i+2]
    return z, v

#Sin aire: comparar con la solucion exacta
z, v = rk4(False, 20000)
print(f"Velocidad de escape: {np.sqrt(2*GM/R)/1e3:.3f} km/s")
print(f"Sin aire  v_inf RK4    = {v[-1]/1e3:.6f} km/s")
print(f"Sin aire  v_inf exacta = {np.sqrt(v0**2 - 2*GM/R)/1e3:.6f} km/s")

#Con aire: comprobar convergencia duplicando N
for N in [20000, 40000]:
    za, va = rk4(True, N)
    print(f"Con aire  v_inf (N = {N}) = {va[-1]/1e3:.6f} km/s")

#Velocidad al salir de la atmosfera (100 km de altura)
z100 = 1 - R/(R + 1e5)
print(f"Con aire  v a 100 km de altura = {np.interp(z100, za, va)/1e3:.3f} km/s")

#Grafica: v contra altura (escala log, sin el punto z = 1)
plt.semilogx(R*z[1:-1]/(1 - z[1:-1])/1e3, v[1:-1]/1e3, label="sin aire")
plt.semilogx(R*za[1:-1]/(1 - za[1:-1])/1e3, va[1:-1]/1e3, label="con aire")
plt.xlabel("altura (km)")
plt.ylabel("v (km/s)")
plt.legend()
plt.show()
