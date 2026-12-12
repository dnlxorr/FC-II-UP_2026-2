"""
Ejercicio 11 - EDP: problema de valor de frontera y metodo de relajacion
Una placa metalica cuadrada de lado 1 m tiene tres bordes a 0 C (en
contacto con un bano de hielo) y el borde superior se calienta con un
perfil T(x, 1) = 100 sin(pi x) C. En estado estacionario la temperatura
cumple la ecuacion de Laplace:
    d2T/dx2 + d2T/dy2 = 0
Solucion exacta: T = 100 sin(pi x) sinh(pi y)/sinh(pi).
a) Resolver por relajacion de Jacobi.
b) Comparar con la exacta en toda la placa.
c) Repetir con una malla el doble de fina y verificar que el error de
   discretizacion baja unas 4 veces (metodo de orden h^2).
"""
import numpy as np
import matplotlib.pyplot as plt

T0 = 100.0

def resolver(M, tol=1e-10):
    x = np.linspace(0, 1, M + 1)
    T = np.zeros((M + 1, M + 1))      # T[i, j]: i = fila (y), j = columna (x)
    T[M, :] = T0*np.sin(np.pi*x)      # borde superior
    it = 0
    while True:
        nuevo = T.copy()
        nuevo[1:M, 1:M] = 0.25*(T[2:, 1:M] + T[:M-1, 1:M] + T[1:M, 2:] + T[1:M, :M-1])
        cambio = np.max(abs(nuevo - T))
        T = nuevo
        it += 1
        if cambio < tol:
            return x, T, it

def exacta(x, y):
    X, Y = np.meshgrid(x, y)
    return T0*np.sin(np.pi*X)*np.sinh(np.pi*Y)/np.sinh(np.pi)

print("  M    iteraciones   error max (C)")
err_ant = None
for M in [20, 40]:
    x, T, it = resolver(M)
    err = np.max(abs(T - exacta(x, x)))
    razon = "" if err_ant is None else f"  (bajo {err_ant/err:.2f} veces)"
    print(f"{M:4d}    {it:6d}        {err:.2e}{razon}")
    err_ant = err

print(f"\nT en el centro: {T[20, 20]:.4f} C, exacta {exacta([0.5], [0.5])[0, 0]:.4f} C")

#Grafica
plt.imshow(T, origin='lower', extent=[0, 1, 0, 1], cmap='inferno')
plt.colorbar(label="T (C)")
plt.contour(x, x, T, 10, colors='w', linewidths=0.6)
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.show()
