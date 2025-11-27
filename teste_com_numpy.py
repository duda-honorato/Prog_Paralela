from mpi4py import MPI
import numpy as np
import time

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# ajuste N conforme necessário; evite literais acidentais com zeros a mais
N_total = 100_000_0000  # total de pontos (ajuste aqui)
N = N_total // size    # pontos por processo

# Tamanho do bloco: escolha para caber na sua RAM. Ex.: 1e6 -> ~8 MB (float32)
block = 1_000_000

rng = np.random.default_rng(seed=rank + 12345)  # RNG por processo (reprodutível)

start = time.time()
inside_local = np.int64(0)

# número de blocos inteiros e resto
full_blocks = N // block
rest = N % block

for _ in range(full_blocks):
    # gera bloco com float32 para economizar memória
    pts = rng.random((block, 2), dtype=np.float32)  # shape (block, 2)
    # soma condicional (vetorizado)
    d2 = pts[:, 0]*pts[:, 0] + pts[:, 1]*pts[:, 1]
    inside_local += np.sum(d2 <= 1.0, dtype=np.int64)

# último bloco (resto)
if rest:
    pts = rng.random((rest, 2), dtype=np.float32)
    d2 = pts[:, 0]*pts[:, 0] + pts[:, 1]*pts[:, 1]
    inside_local += np.sum(d2 <= 1.0, dtype=np.int64)

end = time.time()
local_time = end - start

# reduce usando Python int (safe) ou np.int64
total_inside = comm.reduce(int(inside_local), op=MPI.SUM, root=0)
max_time = comm.reduce(local_time, op=MPI.MAX, root=0)

# Print por processo
print(f"Processo {rank}/{size-1} -> inside_local={int(inside_local)}, tempo={local_time:.6f}s")

if rank == 0:
    total_points = N * size  # isto é Python int; seguro
    pi_est = 4.0 * total_inside / total_points
    print("\n=============== RESULTADO FINAL ===============")
    print(f"Estimativa de PI: {pi_est}")
    print(f"Tempo total (maior entre processos): {max_time:.6f} segundos")
