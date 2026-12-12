"""
Ejercicio 11 - EDP: problema de valor de frontera y metodo de relajacion
Una caja metalica cuadrada de lado a = 1 m tiene tres paredes a 0 V y la
pared superior a V = 1 V (aislada de las demas). Dentro no hay carga,
asi que el potencial cumple la ecuacion de Laplace:
    d2(phi)/dx2 + d2(phi)/dy2 = 0
a) Resolver por relajacion de Jacobi: cada punto pasa a ser el promedio
   de sus cuatro vecinos, hasta que nada cambie.
b) Comprobar que en el centro phi = V/4 (argumento de superposicion).
c) Comparar en otro punto con la serie de Fourier exacta:
   phi = sum_{n impar} 4V/(n pi) sin(n pi x/a) sinh(n pi y/a)/sinh(n pi)
"""
import numpy as np
import matplotlib.pyplot as plt

a, V = 1.0, 1.0
M = 40                 # intervalos por lado
tol = 1e-7

#phi[i, j]: i = fila (y), j = columna (x)
phi = np.zeros((M + 1, M + 1))
phi[M, :] = V          # pared superior

#Relajacion de Jacobi (vectorizada con numpy)
it = 0
while True:
    nuevo = phi.copy()
    nuevo[1:M, 1:M] = 0.25*(phi[2:, 1:M] + phi[:M-1, 1:M] + phi[1:M, 2:] + phi[1:M, :M-1])
    cambio = np.max(abs(nuevo - phi))
    phi = nuevo
    it += 1
    if cambio < tol:
        break

#Serie de Fourier exacta en un punto
def exacta(x, y, nmax=199):
    s = 0.0
    for n in range(1, nmax + 1, 2):
        s += 4*V/(n*np.pi)*np.sin(n*np.pi*x/a)*np.sinh(n*np.pi*y/a)/np.sinh(n*np.pi)
    return s

print(f"Iteraciones de Jacobi: {it}")
print(f"phi en el centro: {phi[M//2, M//2]:.5f} V   (exacto V/4 = {V/4:.5f} V)")
print(f"phi en (a/2, 3a/4): {phi[3*M//4, M//2]:.5f} V   (serie: {exacta(a/2, 3*a/4):.5f} V)")
print(f"phi en (a/4, a/4):  {phi[M//4, M//4]:.5f} V   (serie: {exacta(a/4, a/4):.5f} V)")

#Grafica
plt.imshow(phi, origin='lower', extent=[0, a, 0, a], cmap='inferno')
plt.colorbar(label="phi (V)")
plt.contour(np.linspace(0, a, M + 1), np.linspace(0, a, M + 1), phi, 10, colors='w', linewidths=0.6)
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.show()
