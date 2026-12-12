"""
Ejercicio 12 - EDP: metodos rapidos para problemas de valor de frontera
Un capacitor de dos placas (lineas de longitud 0.4 m, a +1 V y -1 V,
separadas 0.4 m) esta dentro de una caja cuadrada de 1 m conectada a
tierra (0 V). Resolver la ecuacion de Laplace y comparar cuantas
iteraciones necesitan:
  - Jacobi
  - Gauss-Seidel (usa los valores nuevos en cuanto los calcula)
  - Sobrerrelajacion (SOR): phi <- phi + w (promedio - phi), 1 < w < 2,
    con el w optimo teorico w_opt = 2/(1 + sin(pi/M)).
Todos se detienen cuando el cambio maximo en una iteracion es < tol.
Ojo: eso no garantiza el mismo error. Por eso se compara cada resultado
con una solucion de referencia muy precisa.
"""
import time
import numpy as np
import matplotlib.pyplot as plt

M = 40
tol = 1e-6

#Condiciones: caja a 0 V y dos placas internas fijas
fijo = np.zeros((M + 1, M + 1), bool)
fijo[0, :] = fijo[M, :] = fijo[:, 0] = fijo[:, M] = True
fijo[12:29, 12] = True          # placa izquierda
fijo[12:29, 28] = True          # placa derecha

def inicial():
    phi = np.zeros((M + 1, M + 1))
    phi[12:29, 12] = 1.0
    phi[12:29, 28] = -1.0
    return phi

#Jacobi (vectorizado)
def jacobi(tol):
    phi = inicial()
    it = 0
    while True:
        nuevo = phi.copy()
        nuevo[1:M, 1:M] = 0.25*(phi[2:, 1:M] + phi[:M-1, 1:M] + phi[1:M, 2:] + phi[1:M, :M-1])
        nuevo[fijo] = phi[fijo]          # las placas no cambian
        cambio = np.max(abs(nuevo - phi))
        phi = nuevo
        it += 1
        if cambio < tol:
            return phi, it

#Gauss-Seidel con sobrerrelajacion (w = 1 es Gauss-Seidel puro)
def sor(w, tol):
    phi = inicial()
    it = 0
    while True:
        cmax = 0.0
        for i in range(1, M):
            for j in range(1, M):
                if fijo[i, j]:
                    continue
                prom = 0.25*(phi[i+1, j] + phi[i-1, j] + phi[i, j+1] + phi[i, j-1])
                cambio = w*(prom - phi[i, j])
                phi[i, j] += cambio
                cmax = max(cmax, abs(cambio))
        it += 1
        if cmax < tol:
            return phi, it

#Solucion de referencia: SOR con tolerancia muy estricta
w_opt = 2/(1 + np.sin(np.pi/M))
phi_ref, _ = sor(w_opt, 1e-12)

phiJ, itJ = jacobi(tol)
print("Metodo             iteraciones   error real (V)")
print(f"{'Jacobi':18s} {itJ:6d}        {np.max(abs(phiJ - phi_ref)):.1e}")

for w in [1.0, 1.5, w_opt, 1.98]:
    t0 = time.perf_counter()
    phi, it = sor(w, tol)
    nombre = "Gauss-Seidel" if w == 1.0 else f"SOR w = {w:.3f}"
    err = np.max(abs(phi - phi_ref))
    print(f"{nombre:18s} {it:6d}        {err:.1e}   ({time.perf_counter() - t0:.2f} s)")
    if w == w_opt:
        phiS = phi

print(f"\nw optimo teorico: {w_opt:.4f}")
print(f"phi en el centro del capacitor: {phiS[M//2, M//2]:.1e} V (por simetria: 0)")

#Grafica del potencial
plt.imshow(phiS, origin='lower', extent=[0, 1, 0, 1], cmap='RdBu_r')
plt.colorbar(label="phi (V)")
plt.contour(np.linspace(0, 1, M + 1), np.linspace(0, 1, M + 1), phiS, 15, colors='k', linewidths=0.5)
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.show()
