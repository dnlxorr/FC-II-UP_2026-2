"""
Ejercicio 9 - Valores de frontera: metodo de relajacion
Junto a un electrodo cargado sumergido en agua salada, los iones forman
una "doble capa electrica" que apantalla su potencial. En unidades
adimensionales (psi = e phi/kT, x en longitudes de Debye) el potencial
cumple la ecuacion de Poisson-Boltzmann:
    psi'' = sinh(psi),   psi(0) = psi0 = 4  (unos 100 mV a 25 C)
y psi -> 0 lejos del electrodo (se usa x = 10 como "lejos").
a) Discretizar y resolver por relajacion de Jacobi (no lineal, linealizada
   en cada punto para que sea estable).
b) Comparar con la solucion exacta de Gouy-Chapman:
   psi = 4 artanh( tanh(psi0/4) exp(-x) )
c) Comparar con la aproximacion lineal de Debye-Huckel psi0 exp(-x).
d) Comprobar la pendiente en el electrodo (proporcional a la carga
   superficial, ecuacion de Grahame): psi'(0) = -2 sinh(psi0/2).
"""
import numpy as np
import matplotlib.pyplot as plt

psi0 = 4.0
X = 10.0
N = 400
h = X/N
x = h*np.arange(N + 1)
exacta = 4*np.arctanh(np.tanh(psi0/4)*np.exp(-x))

#Condiciones de frontera y valor inicial
psi = np.zeros(N + 1)
psi[0] = psi0
psi[N] = exacta[N]

#Relajacion de Jacobi linealizada (Newton en cada punto):
#  sinh(psi_nuevo) ~ sinh(psi) + cosh(psi) (psi_nuevo - psi), que da
#  psi_i = (psi_{i-1} + psi_{i+1} - h^2 (sinh - psi cosh)) / (2 + h^2 cosh)
#Ojo: la version ingenua psi_i = (psi_{i-1} + psi_{i+1} - h^2 sinh(psi_i))/2
#diverge (el modo que oscila punto a punto crece).
it = 0
while True:
    nuevo = psi.copy()
    p = psi[1:N]
    nuevo[1:N] = (psi[:N-1] + psi[2:] - h**2*(np.sinh(p) - p*np.cosh(p)))/(2 + h**2*np.cosh(p))
    cambio = np.max(abs(nuevo - psi))
    psi = nuevo
    it += 1
    if cambio < 1e-12:
        break

print(f"Iteraciones de Jacobi: {it}")
print(f"Error max frente a Gouy-Chapman: {np.max(abs(psi - exacta)):.2e}")

#Pendiente en el electrodo (diferencia hacia adelante de 2o orden)
dpsi0 = (-3*psi[0] + 4*psi[1] - psi[2])/(2*h)
print(f"psi'(0): relajacion {dpsi0:.4f}, Grahame {-2*np.sinh(psi0/2):.4f}")

#Comparacion con la teoria lineal
lineal = psi0*np.exp(-x)
for xv in [0.5, 1, 2, 4]:
    i = int(round(xv/h))
    print(f"x = {xv}:  no lineal {psi[i]:.4f}   lineal {lineal[i]:.4f}")

#Grafica
plt.plot(x, psi, label="relajacion (no lineal)")
plt.plot(x, exacta, 'k--', label="Gouy-Chapman exacta")
plt.plot(x, lineal, ':', label="Debye-Huckel lineal")
plt.xlim(0, 5)
plt.xlabel("x / longitud de Debye")
plt.ylabel("e phi / kT")
plt.legend()
plt.show()
