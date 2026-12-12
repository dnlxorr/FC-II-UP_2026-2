"""
Ejercicio 1 - Metodo de Euler
Un tanque cilindrico (radio 0.5 m) con agua hasta h0 = 2 m se vacia por
un orificio de 2 cm de diametro en el fondo. Por la ley de Torricelli
(el agua sale con v = sqrt(2 g h)), la altura cumple
    dh/dt = -(a/A) sqrt(2 g h),
con A el area del tanque y a la del orificio.
Solucion exacta: sqrt(h) = sqrt(h0) - (a/A) sqrt(g/2) t.
a) Resolver con Euler y comparar h(t = 1000 s) con la exacta.
b) Verificar que el error es proporcional al paso.
c) Hallar el tiempo de vaciado y compararlo con el exacto.
"""
import numpy as np
import matplotlib.pyplot as plt

#Parametros
g = 9.81
A = np.pi*0.5**2           # area del tanque (m^2)
a = np.pi*0.01**2          # area del orificio (m^2)
h0 = 2.0                   # altura inicial (m)
c = a/A*np.sqrt(2*g)

def f(h, t):
    return -c*np.sqrt(max(h, 0.0))     # max evita la raiz de un negativo

def exacta(t):
    s = np.sqrt(h0) - a/A*np.sqrt(g/2)*t
    return np.maximum(s, 0)**2

t_vacio = np.sqrt(h0)*A/a*np.sqrt(2/g)

#Metodo de Euler (dt es el paso; h es la altura)
def euler(dt, tf):
    n = int(round(tf/dt))
    t = dt*np.arange(n + 1)
    h = np.zeros(n + 1)
    h[0] = h0
    for i in range(n):
        h[i+1] = h[i] + dt*f(h[i], t[i])
    return t, h

#Tiempo de vaciado: avanzar hasta que la altura cruce cero
def tiempo_vaciado(dt):
    t, h = 0.0, h0
    while True:
        h_nuevo = h + dt*f(h, t)
        if h_nuevo <= 0:
            return t + dt*h/(h - h_nuevo)   # interpolacion lineal
        t, h = t + dt, h_nuevo

#a) y b) Error en t = 1000 s
print(f"h exacta en t = 1000 s: {exacta(1000):.6f} m\n")
print("  dt (s)    h(1000)     error      razon")
err_ant = None
for dt in [40, 20, 10, 5]:
    t, h = euler(dt, 1000)
    err = abs(h[-1] - exacta(1000))
    razon = "" if err_ant is None else f"{err_ant/err:.3f}"
    print(f"{dt:6d}    {h[-1]:.6f}   {err:.2e}   {razon}")
    err_ant = err

#c) Tiempo de vaciado
print(f"\nTiempo de vaciado exacto: {t_vacio:.2f} s = {t_vacio/60:.1f} min")
for dt in [40, 20, 10, 5]:
    tv = tiempo_vaciado(dt)
    print(f"   Euler dt = {dt:2d} s: {tv:.2f} s  (error {abs(tv - t_vacio):.2f} s)")

#Grafica
t, h = euler(40, 1600)
tt = np.linspace(0, t_vacio, 300)
plt.plot(tt, exacta(tt), 'k', label="exacta")
plt.plot(t, h, 'o', ms=4, label="Euler dt = 40 s")
plt.xlabel("t (s)")
plt.ylabel("h (m)")
plt.legend()
plt.show()
