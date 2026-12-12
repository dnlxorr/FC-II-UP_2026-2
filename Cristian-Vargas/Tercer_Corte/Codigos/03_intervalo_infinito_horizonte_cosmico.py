"""
Ejercicio 3 - Solucion sobre intervalos infinitos
En un universo en expansion con factor de escala a(t) (a = 1 hoy), la
distancia comovil que la luz emitida HOY podra recorrer en todo el
futuro es el horizonte de eventos:
    d(chi)/da = c/(a^2 H(a)),   a de 1 a infinito,
    H(a) = H0 sqrt(Om/a^3 + OL)   (materia + constante cosmologica).
Con H0 = 67.4 km/s/Mpc, Om = 0.315, OL = 0.685 (valores aproximados de
Planck 2018):
a) Calcular el horizonte con RK4, usando el cambio a = 1/(1 - u), que
   lleva a en [1, inf) a u en [0, 1). Comparar con scipy.integrate.quad.
b) Hallar el corrimiento al rojo z a partir del cual una galaxia ya es
   inalcanzable: una senal enviada hoy nunca le llegara.
"""
import numpy as np
from scipy.integrate import quad
import matplotlib.pyplot as plt

#Parametros
c = 299792.458            # km/s
H0 = 67.4                 # km/s/Mpc
Om, OL = 0.315, 0.685
Gal = 3.2616e-3           # 1 Mpc = 3.2616e-3 miles de millones de anos luz

def H(a):
    return H0*np.sqrt(Om/a**3 + OL)

#Lado derecho en la variable u: d(chi)/du = c/H(a), ya que da/du = a^2
def f(chi, u):
    if u >= 1.0:
        return c/(H0*np.sqrt(OL))      # limite exacto cuando a -> infinito
    return c/H(1/(1 - u))

#RK4 general
def rk4(f, y0, x0, x1, N):
    h = (x1 - x0)/N
    x, y = x0, y0
    xs, ys = [x], [y]
    for i in range(N):
        k1 = h*f(y, x)
        k2 = h*f(y + k1/2, x + h/2)
        k3 = h*f(y + k2/2, x + h/2)
        k4 = h*f(y + k3, x + h)
        y += (k1 + 2*k2 + 2*k3 + k4)/6
        x += h
        xs.append(x); ys.append(y)
    return np.array(xs), np.array(ys)

#a) Horizonte de eventos
u, chi = rk4(f, 0.0, 0.0, 1.0, 1000)
chi_eh = chi[-1]
chi_quad = quad(lambda a: c/(a**2*H(a)), 1, np.inf)[0]
print(f"Distancia de Hubble c/H0: {c/H0:.1f} Mpc = {c/H0*Gal:.2f} Gal")
print(f"Horizonte de eventos RK4:  {chi_eh:.3f} Mpc = {chi_eh*Gal:.2f} Gal")
print(f"Horizonte de eventos quad: {chi_quad:.3f} Mpc")

#b) Galaxia mas lejana alcanzable: integrar hacia el pasado (a < 1)
#   hasta que la distancia comovil iguale al horizonte
#Como a decrece (da < 0), se usa -c/(a^2 H) para que chi crezca
g = lambda chi, a: -c/(a**2*H(a))
a, chi_p = rk4(g, 0.0, 1.0, 0.05, 20000)
a_lim = np.interp(chi_eh, chi_p, a)
print(f"\nInalcanzables hoy: galaxias con z > {1/a_lim - 1:.2f}")

#Grafica: integrando en la variable u (finito en u = 1)
uu = np.linspace(0, 1, 200)
plt.plot(uu, [f(0, x)*Gal for x in uu])
plt.xlabel("u  (a = 1/(1-u))")
plt.ylabel("d(chi)/du (Gal)")
plt.title("El infinito se vuelve un punto normal")
plt.show()
