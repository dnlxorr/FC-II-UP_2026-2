"""
Ejercicio 7 - Solucion con paso variable (RK4 adaptativo)
Una sonda llega a Jupiter con velocidad v_inf = 10 km/s y parametro de
impacto elegido para pasar a ~3 radios jovianos del centro (sobrevuelo
o asistencia gravitatoria). Lejos de Jupiter casi no pasa nada y cerca
todo ocurre en pocas horas: ideal para paso variable.
Se integra en el sistema de Jupiter (km, s), desde r0 = 2e7 km hasta
volver a r0, durante el tiempo exacto 2 t0 que da la ecuacion de Kepler
hiperbolica.
Comprobaciones con la orbita hiperbolica exacta:
 - la sonda vuelve a r0 con la misma rapidez (energia),
 - el angulo entre la velocidad de entrada y de salida.
"""
import numpy as np
import matplotlib.pyplot as plt

#Parametros
GM = 1.26687e8            # km^3/s^2 (Jupiter)
RJ = 71492.0              # km
vinf = 10.0               # km/s
rp_obj = 3*RJ
b = rp_obj*np.sqrt(1 + 2*GM/(rp_obj*vinf**2))   # parametro de impacto
r0 = 2e7

#Estado inicial s = [x, y, vx, vy]
v0 = np.sqrt(vinf**2 + 2*GM/r0)
s0 = np.array([-np.sqrt(r0**2 - b**2), b, v0, 0.0])

#Elementos de la hiperbola a partir del estado inicial
hmom = s0[0]*s0[3] - s0[1]*s0[2]           # momento angular por unidad de masa
p = hmom**2/GM                            # semilatus rectum
e = np.sqrt(1 + vinf**2*hmom**2/GM**2)     # excentricidad
a = GM/vinf**2                            # semieje (hiperbola)
F0 = np.arccosh((r0/a + 1)/e)             # anomalia hiperbolica en r0
t0 = np.sqrt(a**3/GM)*(e*np.sinh(F0) - F0)   # tiempo de r0 al periapsis
nu0 = np.arccos((p/r0 - 1)/e)             # anomalia verdadera en r0
desv_exacta = 2*np.arctan(np.sin(nu0)/(e + np.cos(nu0)))

def f(s):
    x, y, vx, vy = s
    r3 = (x**2 + y**2)**1.5
    return np.array([vx, vy, -GM*x/r3, -GM*y/r3])

def rk4(s, h):
    k1 = h*f(s)
    k2 = h*f(s + k1/2)
    k3 = h*f(s + k2/2)
    k4 = h*f(s + k3)
    return s + (k1 + 2*k2 + 2*k3 + k4)/6

#RK4 adaptativo (doble paso)
delta = 1e-6                  # precision deseada (km por segundo)
T = 2*t0
s = s0.copy()
t, h = 0.0, 100.0
xs, ys, hs, rs = [s[0]], [s[1]], [], []
rechazos = 0
while t < T - 1e-6:
    if t + 2*h > T:
        h = (T - t)/2
    s1 = rk4(rk4(s, h), h)
    s2 = rk4(s, 2*h)
    err = np.hypot(s1[0] - s2[0], s1[1] - s2[1])/30
    rho = h*delta/err if err > 0 else 16.0
    if rho >= 1:
        t += 2*h
        s = s1
        xs.append(s[0]); ys.append(s[1]); hs.append(h); rs.append(np.hypot(s[0], s[1]))
    else:
        rechazos += 1
    h = h*min(rho**0.25, 2.0)

hs = np.array(hs)
desv = np.arccos(np.dot(s0[2:], s[2:])/(np.hypot(*s0[2:])*np.hypot(*s[2:])))

print(f"Excentricidad e = {e:.4f}, periapsis exacto {p/(1 + e)/RJ:.3f} RJ")
print(f"Duracion del sobrevuelo 2 t0 = {T/86400:.1f} dias")
print(f"Pasos aceptados: {len(hs)}, rechazados: {rechazos}")
print(f"h minimo = {hs.min():.0f} s, h maximo = {hs.max()/3600:.1f} h")
print(f"\nr final / r0 = {np.hypot(s[0], s[1])/r0:.8f}")
print(f"rapidez final / inicial = {np.hypot(*s[2:])/v0:.8f}")
print(f"Desviacion: RK4 {np.degrees(desv):.5f} grados, exacta {np.degrees(desv_exacta):.5f} grados")
print(f"Desviacion asintotica 2 arcsin(1/e) = {np.degrees(2*np.arcsin(1/e)):.3f} grados")

#Grafica
plt.subplot(1, 2, 1)
plt.plot(np.array(xs)/RJ, np.array(ys)/RJ, '.-', ms=3)
plt.gca().add_patch(plt.Circle((0, 0), 1, color='orange'))
plt.xlim(-20, 20)
plt.ylim(-20, 20)
plt.gca().set_aspect('equal')
plt.xlabel("x (RJ)")
plt.ylabel("y (RJ)")
plt.subplot(1, 2, 2)
plt.loglog(np.array(rs)/RJ, hs, '.')
plt.xlabel("r (RJ)")
plt.ylabel("h (s)")
plt.tight_layout()
plt.show()
