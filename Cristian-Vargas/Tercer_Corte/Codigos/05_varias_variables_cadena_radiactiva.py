"""
Ejercicio 5 - Solucion con mas de una variable
Cadena de desintegracion de los descendientes del radon:
    Po-218 -> Pb-214 -> Bi-214 -> (Pb-210, casi estable en esta escala)
semividas aproximadas: 3.10 min, 26.8 min, 19.9 min.
Con N_A, N_B, N_C, N_D los numeros de nucleos:
    dN_A/dt = -lA N_A
    dN_B/dt =  lA N_A - lB N_B
    dN_C/dt =  lB N_B - lC N_C
    dN_D/dt =  lC N_C
a) Resolver el sistema con RK4 vectorial partiendo de 1e6 nucleos de Po-218.
b) Comparar con las soluciones exactas de Bateman.
c) Hallar cuando N_B es maximo: t = ln(lA/lB)/(lA - lB).
d) Comprobar que el total de nucleos se conserva.
"""
import numpy as np
import matplotlib.pyplot as plt

#Constantes de desintegracion (1/min)
T12 = np.array([3.10, 26.8, 19.9])
lA, lB, lC = np.log(2)/T12
N0 = 1e6

#Lado derecho vectorial
def f(N):
    NA, NB, NC, ND = N
    return np.array([-lA*NA, lA*NA - lB*NB, lB*NB - lC*NC, lC*NC])

def rk4(N, h):
    k1 = h*f(N)
    k2 = h*f(N + k1/2)
    k3 = h*f(N + k2/2)
    k4 = h*f(N + k3)
    return N + (k1 + 2*k2 + 2*k3 + k4)/6

#Integracion
h = 0.1
n = 2400
t = h*np.arange(n + 1)
N = np.zeros((n + 1, 4))
N[0] = [N0, 0, 0, 0]
for i in range(n):
    N[i+1] = rk4(N[i], h)

#Soluciones de Bateman
NB_ex = N0*lA/(lB - lA)*(np.exp(-lA*t) - np.exp(-lB*t))
NC_ex = N0*lA*lB*(np.exp(-lA*t)/((lB - lA)*(lC - lA))
                  + np.exp(-lB*t)/((lA - lB)*(lC - lB))
                  + np.exp(-lC*t)/((lA - lC)*(lB - lC)))

print(f"Error max en N_B: {np.max(abs(N[:, 1] - NB_ex)):.2e} nucleos")
print(f"Error max en N_C: {np.max(abs(N[:, 2] - NC_ex)):.2e} nucleos")
print(f"Total conservado: max |suma - N0| = {np.max(abs(N.sum(axis=1) - N0)):.2e}")

#Maximo de N_B
tmax_ex = np.log(lA/lB)/(lA - lB)
print(f"\nN_B maximo en t = {t[np.argmax(N[:, 1])]:.1f} min (exacto {tmax_ex:.2f} min)")
print(f"N_C maximo en t = {t[np.argmax(N[:, 2])]:.1f} min")

#Grafica
nombres = ["Po-218", "Pb-214", "Bi-214", "Pb-210"]
for j in range(4):
    plt.plot(t, N[:, j], label=nombres[j])
plt.xlabel("t (min)")
plt.ylabel("nucleos")
plt.legend()
plt.show()
