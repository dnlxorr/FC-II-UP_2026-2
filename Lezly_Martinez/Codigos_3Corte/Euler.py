import numpy as np
import matplotlib.pyplot as plt

# Parámetros
Ta = 20.0      # temperatura ambiente (°C)
k = 0.1        # constante de enfriamiento (1/min)
T0 = 90.0      # temperatura inicial (°C)
h = 1.0        # paso (min)
t_final = 5.0  # tiempo final (min)

# Número de pasos
N = int(t_final / h)

# Arreglos para guardar resultados
t = np.zeros(N + 1)
T_euler = np.zeros(N + 1)
T_exacta = np.zeros(N + 1)

# Condiciones iniciales
t[0] = 0.0
T_euler[0] = T0
T_exacta[0] = T0

# Método de Euler: T_{n+1} = T_n + h * f(t_n, T_n)
for n in range(N):
    f = -k * (T_euler[n] - Ta)             # f(t, T) = -k (T - Ta)
    T_euler[n + 1] = T_euler[n] + h * f    # paso de Euler
    t[n + 1] = t[n] + h

# Solución exacta: T(t) = Ta + (T0 - Ta) e^(-k t)
T_exacta = Ta + (T0 - Ta) * np.exp(-k * t)

# Error absoluto
error = np.abs(T_exacta - T_euler)

# Tabla de resultados
print(f"{'t (min)':>8} {'Euler':>10} {'Exacta':>10} {'Error':>8}")
for i in range(N + 1):
    print(f"{t[i]:8.0f} {T_euler[i]:10.3f} {T_exacta[i]:10.3f} {error[i]:8.3f}")

# Gráfica
plt.plot(t, T_euler, 'o--', label='Euler')
plt.plot(t, T_exacta, '-', label='Exacta')
plt.xlabel('t (min)')
plt.ylabel('T (°C)')
plt.title('Enfriamiento del café: Euler vs solución exacta')
plt.legend()
plt.grid(True)
plt.show()