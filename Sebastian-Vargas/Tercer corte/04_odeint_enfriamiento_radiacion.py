"""
Ejercicio 4 - Solucion con la libreria odeint de Python
Una esfera de acero (radio 5 cm) sale de un horno a 1200 K y se enfria
en aire a 300 K por conveccion y por radiacion:
    m c dT/dt = -h A (T - Ta) - eps sigma A (T^4 - Ta^4)
La ecuacion es no lineal (T^4). Resolver con scipy.integrate.odeint
durante 4 horas y comparar con el modelo de solo conveccion.
a) Tiempo para llegar a 500 K en cada modelo.
b) Fraccion del calor perdido por radiacion.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

#Parametros
r = 0.05                       # radio (m)
rho, c = 7850.0, 490.0         # densidad (kg/m^3) y calor especifico (J/kg K)
hc = 10.0                      # coeficiente de conveccion (W/m^2 K)
eps, sig = 0.8, 5.67e-8        # emisividad y constante de Stefan-Boltzmann
Ta, T0 = 300.0, 1200.0
A = 4*np.pi*r**2
m = rho*4/3*np.pi*r**3

#Lado derecho: odeint pide f(y, t, ...)
def dTdt(T, t, radiacion):
    conv = hc*A*(T - Ta)
    rad = eps*sig*A*(T**4 - Ta**4) if radiacion else 0.0
    return -(conv + rad)/(m*c)

#Resolver con odeint
t = np.linspace(0, 4*3600, 2000)
T_rad = odeint(dTdt, T0, t, args=(True,))[:, 0]
T_conv = odeint(dTdt, T0, t, args=(False,))[:, 0]

#Comprobacion: solo conveccion tiene solucion exacta
T_exacta = Ta + (T0 - Ta)*np.exp(-hc*A*t/(m*c))
print("Error max de odeint (solo conveccion):", np.max(abs(T_conv - T_exacta)), "K")

#a) Tiempo para llegar a 500 K (interpolando la curva invertida)
t500_rad = np.interp(500, T_rad[::-1], t[::-1])
t500_conv = np.interp(500, T_conv[::-1], t[::-1])
print(f"\nTiempo hasta 500 K con radiacion: {t500_rad/60:.1f} min")
print(f"Tiempo hasta 500 K sin radiacion: {t500_conv/60:.1f} min")

#b) Calor perdido por radiacion (regla del trapecio)
P_rad = eps*sig*A*(T_rad**4 - Ta**4)
Q_rad = np.sum((P_rad[1:] + P_rad[:-1])/2*np.diff(t))
Q_total = m*c*(T0 - T_rad[-1])
print(f"\nCalor total perdido: {Q_total/1e6:.3f} MJ")
print(f"Fraccion por radiacion: {100*Q_rad/Q_total:.1f} %")
print(f"Potencia inicial: radiacion {P_rad[0]:.0f} W, conveccion {hc*A*(T0 - Ta):.0f} W")

#Grafica
plt.plot(t/60, T_rad, label="conveccion + radiacion")
plt.plot(t/60, T_conv, label="solo conveccion")
plt.axhline(500, color='gray', ls=':')
plt.xlabel("t (min)")
plt.ylabel("T (K)")
plt.legend()
plt.show()
