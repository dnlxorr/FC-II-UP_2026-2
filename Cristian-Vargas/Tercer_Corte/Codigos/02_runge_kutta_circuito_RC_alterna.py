"""
Ejercicio 2 - Metodo de Runge-Kutta
Un capacitor (C = 1 uF), inicialmente descargado, se conecta en serie con
una resistencia (R = 1 kOhm) a una fuente alterna V(t) = V0 sin(w t),
V0 = 5 V, f = 500 Hz. La carga cumple (ley de Kirchhoff):
    dQ/dt = (V0 sin(w t) - Q/C)/R
Aqui el lado derecho depende explicitamente de t.
a) Resolver con RK4 y comparar con la solucion exacta
   Q = Qp(t) + Q1 exp(-t/RC)  (estado estacionario + transitorio).
b) Estimar el orden del metodo.
c) Medir la amplitud de V_C en estado estacionario y compararla con
   V0/sqrt(1 + (w RC)^2).
"""
import numpy as np
import matplotlib.pyplot as plt

#Parametros
R, C = 1e3, 1e-6
tau = R*C
V0, f0 = 5.0, 500.0
w = 2*np.pi*f0
wt = w*tau

def f(Q, t):
    return (V0*np.sin(w*t) - Q/C)/R

#Solucion exacta
def exacta(t):
    Qp = V0*C/(1 + wt**2)*(np.sin(w*t) - wt*np.cos(w*t))
    return Qp + V0*C*wt/(1 + wt**2)*np.exp(-t/tau)

#Metodo de Runge-Kutta de orden 4
def rk4(Q0, tf, h):
    n = int(round(tf/h))
    t = h*np.arange(n + 1)
    Q = np.zeros(n + 1)
    Q[0] = Q0
    for i in range(n):
        k1 = h*f(Q[i], t[i])
        k2 = h*f(Q[i] + k1/2, t[i] + h/2)
        k3 = h*f(Q[i] + k2/2, t[i] + h/2)
        k4 = h*f(Q[i] + k3, t[i] + h)
        Q[i+1] = Q[i] + (k1 + 2*k2 + 2*k3 + k4)/6
    return t, Q

#a) y b) Error maximo para varios pasos
tf = 10e-3
print("   h (s)      error max (C)    orden")
err_ant = None
for h in [1e-4, 5e-5, 2.5e-5, 1.25e-5]:
    t, Q = rk4(0.0, tf, h)
    err = np.max(abs(Q - exacta(t)))
    orden = "" if err_ant is None else f"{np.log2(err_ant/err):.2f}"
    print(f"{h:.2e}    {err:.3e}       {orden}")
    err_ant = err

#c) Amplitud en estado estacionario (ultimo periodo y medio)
t, Q = rk4(0.0, tf, 1e-5)
VC = Q/C
amp = np.max(abs(VC[t > 7e-3]))
print(f"\nAmplitud de V_C: RK4 {amp:.4f} V, teoria {V0/np.sqrt(1 + wt**2):.4f} V")
print(f"Desfase de V_C respecto a la fuente: {np.degrees(np.arctan(wt)):.1f} grados")

#Grafica
plt.plot(t*1e3, V0*np.sin(w*t), 'k', alpha=0.4, label="fuente")
plt.plot(t*1e3, VC, label="V_C (RK4)")
plt.xlabel("t (ms)")
plt.ylabel("V (V)")
plt.legend()
plt.show()
