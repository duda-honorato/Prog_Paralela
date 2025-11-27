import random
import time

N = 100_000_000  # 100 Milhões de pontos

start = time.time()

inside = 0
for _ in range(N):
    x, y = random.random(), random.random()
    if x*x + y*y <= 1:
        inside += 1

pi = 4 * inside / N
end = time.time()

print("\n=============== RESULTADO FINAL ===============")
print(f"Estimativa de PI: {pi}")
print(f"Tempo de execucao: {end - start:.6f} segundos")

