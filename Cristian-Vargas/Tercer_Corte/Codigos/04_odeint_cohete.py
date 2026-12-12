"""
Ejercicio 4 - Solucion con la libreria odeint de Python
Un cohete de sondeo (m0 = 1000 kg, 700 kg de combustible) quema 10 kg/s
con velocidad de escape u = 2000 m/s y sube verticalmente. Su masa
cambia, asi que la segunda ley queda (ecuacion del cohete):
    dy/dt = v
    dv/dt = (u mdot - F_arrastre)/m(t) - g
con arrastre F = (1/2) rho(y) Cd A v|v| y atmosfera rho = 1.2 exp(-y/8000).
a) Resolver con odeint sin aire y comparar con la solucion exacta
   (Tsiolkovsky con gravedad).
b) Resolver con aire: velocidad al apagar el motor y apogeo.
Detalle: al apagarse el motor el empuje salta a cero. Se le avisa a
odeint con tcrit para que no integre a traves del salto.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

#Parametros
g = 9.81
m0, mp = 1000.0, 700.0
mdot, u = 10.0, 2000.0
tb = mp/mdot                    # fin del quemado (70 s)
Cd, A = 0.5, 0.3

def masa(t):
    return m0 - mdot*min(t, tb)

#Lado derecho: odeint pide f(estado, t, ...)
def deriv(s, t, aire):
    y, v = s
    empuje = u*mdot if t < tb else 0.0
    rho = 1.2*np.exp(-max(y, 0)/8000)
    arrastre = 0.5*rho*Cd*A*v*abs(v) if aire else 0.0
    return [v, (empuje - arrastre)/masa(t) - g]

t = np.linspace(0, 450, 4501)
vacio = odeint(deriv, [0, 0], t, args=(False,), tcrit=[tb])
aire = odeint(deriv, [0, 0], t, args=(True,), tcrit=[tb])

#a) Comparacion con la solucion exacta sin aire
mb = m0 - mp
vb = u*np.log(m0/mb) - g*tb
yb = u*(tb + mb/mdot*np.log(mb/m0)) - g*tb**2/2
apogeo = yb + vb**2/(2*g)
ib = np.searchsorted(t, tb)
print("Sin aire:")
print(f"   v al apagar: odeint {vacio[ib, 1]:.3f} m/s, exacta {vb:.3f} m/s")
print(f"   apogeo:      odeint {vacio[:, 0].max()/1e3:.4f} km, exacto {apogeo/1e3:.4f} km")

#b) Con aire
ia = np.argmax(aire[:, 0])
print("Con aire:")
print(f"   v al apagar: {aire[ib, 1]:.1f} m/s")
print(f"   apogeo: {aire[ia, 0]/1e3:.2f} km en t = {t[ia]:.0f} s")
print(f"   El aire le quita {100*(1 - aire[ia, 0]/apogeo):.1f} % de altura")

#Grafica
plt.subplot(2, 1, 1)
plt.plot(t, vacio[:, 0]/1e3, label="sin aire")
plt.plot(t, aire[:, 0]/1e3, label="con aire")
plt.ylabel("y (km)")
plt.ylim(bottom=0)      # tras tocar el suelo el modelo ya no vale
plt.legend()
plt.subplot(2, 1, 2)
plt.plot(t, vacio[:, 1], label="sin aire")
plt.plot(t, aire[:, 1], label="con aire")
plt.axvline(tb, color='gray', ls=':')
plt.xlabel("t (s)")
plt.ylabel("v (m/s)")
plt.tight_layout()
plt.show()
