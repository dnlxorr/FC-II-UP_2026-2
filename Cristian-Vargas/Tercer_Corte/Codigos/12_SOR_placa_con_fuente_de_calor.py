"""
Ejercicio 12 - EDP: metodos rapidos para problemas de valor de frontera
Una placa cuadrada de silicio (lado a = 1 cm, k = 150 W/m K) genera calor
uniformemente (q = 5e7 W/m^3, como un chip) y sus bordes se mantienen a
la temperatura del disipador. El exceso de temperatura cumple Poisson:
    lap(T) = -q/k
Con x, y en unidades de a y T = (q a^2/k) u, queda lap(u) = -1, u = 0 en
los bordes. Discretizado: u_ij = (suma de vecinos + h^2)/4.
a) Resolver con Gauss-Seidel y con sobrerrelajacion (SOR) para varios w,
   y contar iteraciones. w optimo teorico: 2/(1 + sin(pi/M)).
b) Comparar el centro con la serie exacta
   u(1/2, 1/2) = (16/pi^4) sum_{m,n impares} (-1)^((m+n)/2 - 1)/(m n (m^2 + n^2))
"""
import time
import numpy as np
import matplotlib.pyplot as plt

M = 30
hx = 1/M
tol = 1e-6

#Gauss-Seidel con sobrerrelajacion (w = 1 es Gauss-Seidel puro)
def sor(w, tol):
    u = np.zeros((M + 1, M + 1))
    it = 0
    while True:
        cmax = 0.0
        for i in range(1, M):
            for j in range(1, M):
                prom = 0.25*(u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1] + hx**2)
                cambio = w*(prom - u[i, j])
                u[i, j] += cambio
                cmax = max(cmax, abs(cambio))
        it += 1
        if cmax < tol:
            return u, it

#Referencia muy precisa (misma malla)
w_opt = 2/(1 + np.sin(np.pi/M))
u_ref, _ = sor(w_opt, 1e-13)

print("Metodo             iteraciones   error real")
for w in [1.0, 1.5, w_opt, 1.95]:
    t0 = time.perf_counter()
    u, it = sor(w, tol)
    nombre = "Gauss-Seidel" if w == 1.0 else f"SOR w = {w:.3f}"
    err = np.max(abs(u - u_ref))
    print(f"{nombre:18s} {it:6d}        {err:.1e}   ({time.perf_counter() - t0:.2f} s)")

#Serie exacta en el centro
serie = 0.0
for m in range(1, 200, 2):
    for n in range(1, 200, 2):
        serie += (-1)**((m + n)//2 - 1)/(m*n*(m**2 + n**2))
serie *= 16/np.pi**4
print(f"\nu en el centro: malla {u_ref[M//2, M//2]:.6f}, serie {serie:.6f}")
print("(la diferencia es el error de discretizacion de la malla, ~h^2)")

#Valor fisico
q, a, k = 5e7, 0.01, 150.0
print(f"Exceso de temperatura en el centro: {q*a**2/k*serie:.2f} K")

#Grafica
plt.imshow(u_ref*q*a**2/k, origin='lower', extent=[0, 1, 0, 1], cmap='inferno')
plt.colorbar(label="T - T_bordes (K)")
plt.xlabel("x/a")
plt.ylabel("y/a")
plt.show()
