"""
Ejercicio 6 - Ecuaciones diferenciales de segundo orden
Oscilador amortiguado y forzado (masa en un resorte, por unidad de masa):
    x'' + gam x' + w0^2 x = F0 cos(w t)
con w0 = 2 pi rad/s (1 Hz), gam = 0.5 1/s, F0 = 1 m/s^2.
Se reescribe como sistema de primer orden con v = x'.
a) Para varias frecuencias w, integrar con RK4 hasta que el transitorio
   desaparezca y medir la amplitud estacionaria.
b) Comparar con la curva de resonancia teorica
   A(w) = F0/sqrt((w0^2 - w^2)^2 + (gam w)^2),
   cuyo maximo esta en w_r = sqrt(w0^2 - gam^2/2).
"""
import numpy as np
import matplotlib.pyplot as plt

#Parametros
w0 = 2*np.pi
gam = 0.5
F0 = 1.0

#Sistema: s = [x, v]; el forzamiento depende de t
def f(s, t, w):
    x, v = s
    return np.array([v, F0*np.cos(w*t) - gam*v - w0**2*x])

def rk4(s, t, h, w):
    k1 = h*f(s, t, w)
    k2 = h*f(s + k1/2, t + h/2, w)
    k3 = h*f(s + k2/2, t + h/2, w)
    k4 = h*f(s + k3, t + h, w)
    return s + (k1 + 2*k2 + 2*k3 + k4)/6

def A_teoria(w):
    return F0/np.sqrt((w0**2 - w**2)**2 + (gam*w)**2)

#Amplitud estacionaria: max |x| despues de que el transitorio decae
#(el transitorio cae como exp(-gam t/2): en t = 30 s queda ~ 5e-4)
h, tf, t_med = 0.01, 35.0, 30.0
ws = np.linspace(0.5*w0, 1.5*w0, 21)
amps = []
for w in ws:
    s = np.array([0.0, 0.0])
    t, amp = 0.0, 0.0
    while t < tf:
        s = rk4(s, t, h, w)
        t += h
        if t > t_med:
            amp = max(amp, abs(s[0]))
    amps.append(amp)
amps = np.array(amps)

print("  w/w0    A (RK4)     A (teoria)")
for w, A in zip(ws[::4], amps[::4]):
    print(f"  {w/w0:.2f}   {A:.6f}    {A_teoria(w):.6f}")
print(f"\nError relativo maximo: {np.max(abs(amps/A_teoria(ws) - 1)):.1e}")
print(f"Frecuencia de resonancia w_r = {np.sqrt(w0**2 - gam**2/2):.4f} rad/s (w0 = {w0:.4f})")
print(f"Factor de calidad Q = w0/gam = {w0/gam:.1f}")
print(f"Amplitud en resonancia / amplitud estatica: {A_teoria(w0)/(F0/w0**2):.1f}")

#Grafica
wf = np.linspace(0.5*w0, 1.5*w0, 400)
plt.plot(wf/w0, A_teoria(wf), 'k', label="teoria")
plt.plot(ws/w0, amps, 'o', label="RK4")
plt.xlabel("w/w0")
plt.ylabel("amplitud (m)")
plt.legend()
plt.show()
