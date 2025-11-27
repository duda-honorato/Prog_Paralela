from mpi4py import MPI
import random
import time
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Quantas repetições por tamanho?
NUM_RUNS = 10
tempo_total = time.time()
# Tamanhos totais de pontos
TOTAL_POINTS_LIST = [
    1_000_000,        # 1M
    10_000_000,       # 10M
    100_000_000,      # 100M
    #1_000_000_000     # 1B
]

if rank == 0:
    print("\n=============== INICIANDO TESTES MPI ===============n")
    print(f"Executando com {size} processos\n")

results = []

for TOTAL_POINTS in TOTAL_POINTS_LIST:

    # Cada processo recebe um pedaço
    N_local = TOTAL_POINTS // size

    pi_values = []
    time_values = []

    for _ in range(NUM_RUNS):

        # --- Cálculo Monte Carlo local ---
        start = time.time()
        inside = 0

        for _ in range(N_local):
            x, y = random.random(), random.random()
            if x*x + y*y <= 1:
                inside += 1

        end = time.time()
        local_time = end - start

        # --- Reduções MPI ---
        total_inside = comm.reduce(inside, op=MPI.SUM, root=0)
        max_time = comm.reduce(local_time, op=MPI.MAX, root=0)

        if rank == 0:
            pi_est = 4 * total_inside / TOTAL_POINTS
            pi_values.append(pi_est)
            time_values.append(max_time)

    # Somente o processo 0 registra os resultados
    if rank == 0:
        results.append({
            "points": TOTAL_POINTS,
            "pi_mean": np.mean(pi_values),
            "pi_std": np.std(pi_values),
            "time_mean": np.mean(time_values),
            "time_std": np.std(time_values),
            "runs": NUM_RUNS
        })

tempo_total_final = time.time()
tempo_medio = tempo_total_final - tempo_total

# Processo 0 imprime o relatório final
if rank == 0:
    print(f"Tempo total de execucaoo: {tempo_medio:.2f}")
    print("\n=============== RESULTADOS FINAIS ===============\n")

    for r in results:
        print(f"--- TOTAL POINTS = {r['points']:,} ---")
        print(f"Media PI .............: {r['pi_mean']}")
        print(f"Desvio PI ............: {r['pi_std']}")
        print(f"Media tempo (s) ......: {r['time_mean']:.5f}")
        #print(f"Desvio tempo (s) .....: {r['time_std']:.5f}")
        print(f"(Rodado {r['runs']} vezes)\n")
        

    print("=================================================\n")
