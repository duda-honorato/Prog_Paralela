import random
import matplotlib.pyplot as plt
import numpy as np
import time

# =============================
# Gráfico do círculo e quadrado
# =============================

fig, ax = plt.subplots()
fig.set_size_inches(5, 5)

# Quadrado [-1,1] x [-1,1]
square = plt.Rectangle((-1, -1), 2, 2, color='lightcoral', alpha=0.4)

# Círculo de raio 1
circle = plt.Circle((0, 0), 1, color='lightblue', alpha=0.6)

ax.add_patch(square)
ax.add_patch(circle)

ax.set_xlim(-1, 1)
ax.set_ylim(-1, 1)
ax.set_xticks([-1, -0.5, 0, 0.5, 1])
ax.set_yticks([-1, -0.5, 0, 0.5, 1])
ax.set_aspect('equal')
plt.title("Área do círculo dentro do quadrado")

plt.show()

# =============================
# Monte Carlo com gráfico dos pontos
# =============================

N = 100_00  # Use menos pontos para visualizar! (100k é bom)
x = np.random.uniform(-1, 1, N)
y = np.random.uniform(-1, 1, N)

dist = x*x + y*y
inside_mask = dist <= 1

x_inside = x[inside_mask]
y_inside = y[inside_mask]
x_outside = x[~inside_mask]
y_outside = y[~inside_mask]

# =============================
# Nova figura com pontos
# =============================
fig, ax = plt.subplots()
fig.set_size_inches(5, 5)

# Plota pontos dentro e fora
ax.scatter(x_inside, y_inside, s=1, color='blue', label='Dentro do círculo')
ax.scatter(x_outside, y_outside, s=1, color='red', label='Fora do círculo')

# Plota o círculo verdadeiro
circle = plt.Circle((0, 0), 1, fill=False, color='black')
ax.add_patch(circle)

ax.set_xlim(-1, 1)
ax.set_ylim(-1, 1)
ax.set_aspect('equal')
plt.legend()
plt.title("Método de Monte Carlo — Estimativa de π")
plt.show()

# =============================
# Cálculo de PI
# =============================

start = time.time()

inside = np.sum(dist <= 1)
pi = 4 * inside / N

end = time.time()

print(f"Estimativa de PI: {pi}")
print(f"Tempo de execução: {end - start:.6f} s")
