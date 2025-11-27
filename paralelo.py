from mpi4py import MPI
import random
import time

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

N = 100_000_0000 // size  # 100 Milhões de pontos / Numero de processos

start = time.time()

inside = 0
for _ in range(N):
    x, y = random.random(), random.random()
    if x*x + y*y <= 1:
        inside += 1

end = time.time()
local_time = end - start

total_inside = comm.reduce(inside, op=MPI.SUM, root=0)
max_time = comm.reduce(local_time, op=MPI.MAX, root=0)  

if rank == 0:
    pi = 4 * total_inside / (N * size)
    print("\n=============== RESULTADO FINAL ===============")
    print(f"Estimativa de PI: {pi}")
    print(f"Tempo de execucao: {max_time:.6f} segundos")


