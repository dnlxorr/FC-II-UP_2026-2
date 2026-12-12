"""
Ejercicio 9 - Valores de frontera: metodo de relajacion
Una aleta cilindrica de aluminio (k = 200 W/m K, diametro 5 mm,
L = 10 cm) sale de una pared a 100 C hacia aire a 25 C
(h = 25 W/m^2 K). Con theta = T - Ta, en estado estacionario:
    d2(theta)/dx2 = m^2 theta,   m^2 = h P/(k A) = 4h/(k D)
Fronteras: theta(0) = 75 C (base), d(theta)/dx = 0 en x = L (punta aislada).
a) Discretizar con diferencias finitas y resolver por relajacion (Jacobi).
b) Comparar con la solucion exacta theta = theta_b cosh(m(L-x))/cosh(mL).
c) Calcular el calor que disipa la aleta y su eficiencia.
"""
import numpy as np
import matplotlib.pyplot as plt

#Parametros
k, hc, Dm, L = 200.0, 25.0, 0.005, 0.10
thb = 75.0                      # 100 C - 25 C
m = np.sqrt(4*hc/(k*Dm))
Ac = np.pi*Dm**2/4              # area transversal
P = np.pi*Dm                    # perimetro

#Malla
N = 50
dx = L/N
x = dx*np.arange(N + 1)
th = np.zeros(N + 1)
th[0] = thb
c = 2 + (m*dx)**2

#Relajacion de Jacobi
it = 0
while True:
    nuevo = th.copy()
    nuevo[1:N] = (th[0:N-1] + th[2:N+1])/c
    nuevo[N] = 2*th[N-1]/c      # punta aislada: nodo fantasma th[N+1] = th[N-1]
    cambio = np.max(abs(nuevo - th))
    th = nuevo
    it += 1
    if cambio < 1e-10:
        break

#Solucion exacta
th_ex = thb*np.cosh(m*(L - x))/np.cosh(m*L)

print(f"mL = {m*L:.3f}")
print(f"Iteraciones de Jacobi: {it}")
print(f"Error maximo frente a la exacta: {np.max(abs(th - th_ex)):.2e} C")
print(f"T en la punta: numerica {th[-1] + 25:.3f} C, exacta {th_ex[-1] + 25:.3f} C")

#Calor en la base: Q = -k A dtheta/dx (derivada de 2o orden hacia adelante)
dthdx = (-3*th[0] + 4*th[1] - th[2])/(2*dx)
Q_num = -k*Ac*dthdx
Q_ex = np.sqrt(hc*P*k*Ac)*thb*np.tanh(m*L)
print(f"\nCalor disipado: numerico {Q_num:.4f} W, exacto {Q_ex:.4f} W")
print(f"Eficiencia de la aleta tanh(mL)/(mL) = {np.tanh(m*L)/(m*L):.3f}")

#Grafica
plt.plot(x*100, th + 25, 'o', ms=3, label="relajacion")
plt.plot(x*100, th_ex + 25, 'k', label="exacta")
plt.xlabel("x (cm)")
plt.ylabel("T (C)")
plt.legend()
plt.show()
