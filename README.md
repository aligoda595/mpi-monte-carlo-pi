# Distributed Monte Carlo Pi Estimation using MPI

A distributed high-performance computing capstone project implementing Monte Carlo estimation of Pi using Python, NumPy, and MPI (mpi4py / OpenMPI), complete with an Oracle serial baseline, multi-process benchmarking, and statistical RNG correlation debugging.

## 1. Mathematical Formulation
Random points (x, y) are uniformly sampled inside [-1, 1] x [-1, 1] (area 4). The fraction of points falling inside the inscribed unit circle (x^2 + y^2 <= 1, area Pi) approximates Pi / 4:

Pi approx 4 * (N_inside / N_total)

## 2. Repository Structure
* mc_pi_mpi.py - Serial Oracle baseline and distributed MPI implementation.
* hostfile - Cluster/node slot configuration for mpirun.

## 3. How to Run
Run with 4 MPI ranks on 40,000,000 samples:
mpirun --hostfile hostfile -np 4 python3 mc_pi_mpi.py -n 40000000

## 4. Correctness Verification (Oracle Check, N = 40,000,000)
* Serial Oracle Pi: 3.14159660 (Hits: 31,415,966)
* MPI (np=1) Pi: 3.14159660 (Hits: 31,415,966)
* Absolute Difference: 0.00000000

## 5. Performance Benchmark Results (N = 40,000,000)

| Execution Mode | MPI Ranks (-np) | Estimated Pi | Circle Hits | Execution Time (s) | Speedup vs. Serial |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Serial (Oracle) | 1 | 3.14159660 | 31,415,966 | 0.4523s | 1.00x |
| MPI Distributed | 1 | 3.14159660 | 31,415,966 | 0.3777s | 1.20x |
| MPI Distributed | 2 | 3.14170050 | 31,417,005 | 0.2700s | 1.68x |
| MPI Distributed | 4 | 3.14139840 | 31,413,984 | 0.1746s | 2.59x |

## 6. Real Bug Found & Fixed with Evidence
* Bug (--mode buggy): Using the same static seed=42 across all 4 MPI ranks caused every process to generate identical random numbers (Hits = 15,710,620 = 4 * 3,927,655, Pi = 3.14212400).
* Fix (--mode good): Used np.random.SeedSequence([seed, rank]) so each rank gets an independent stream (Hits = 15,707,282, Pi = 3.14145640).
