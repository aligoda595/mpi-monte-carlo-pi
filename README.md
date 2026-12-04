# Distributed Monte Carlo Pi Estimation (MPI)

Repository: https://github.com/aligoda595/mpi-monte-carlo-pi

## Overview
This project estimates $\pi$ using uniform random sampling inside $[-1, 1]^2$ and checking points inside the unit circle ($x^2 + y^2 \le 1$), where $\pi \approx 4 \times \frac{N_{\text{inside}}}{N_{\text{total}}}$.

Work is distributed across MPI ranks using sample partitioning (`base_n` + remainder across first `rem` ranks), batched `NumPy` generation (`batch_size = 5,000,000`), and reduction via `MPI.SUM`.

## Repository Structure
- `src/serial/serial_pi.py`: Single-process serial baseline (`E1`).
- `src/distributed/mc_pi_mpi.py`: Distributed MPI implementation with `--mode good` and `--mode buggy`.
- `tests/test_correctness.py`: Correctness check comparing MPI against Serial baseline (`E2`).
- `benchmarks/run_benchmarks.py`: Multi-worker timing, speedup, efficiency, CSV export, and speedup chart (`E3`, `E4`).
- `Dockerfile` & `docker-compose.yml`: Containerized environment and MPI execution.
- `data/` & `docs/`: Data notes, documentation, slides, and artifacts.
- `CONTRIBUTIONS.md`: Team roles and responsibilities.

## Running the Project
- Serial baseline:
  ```bash
  python src/serial/serial_pi.py -n 40000000
  ```
- MPI distributed run:
  ```bash
  mpiexec -n 4 python src/distributed/mc_pi_mpi.py -n 40000000 --mode good
  ```
- Correctness check:
  ```bash
  mpiexec -n 1 python tests/test_correctness.py -n 40000000 --mode good
  ```
- Benchmarks & Speedup chart:
  ```bash
  python benchmarks/run_benchmarks.py
  ```

## Failure Log (`E5`): Shared RNG Seed vs. Independent Streams
- **Issue (`--mode buggy`):** Passing the same `seed` to every MPI rank caused identical random sequences across ranks, producing a multiple of the rank count for hits on 20,000,000 samples across 4 ranks (`Hits = 15,710,620`, $\pi = 3.14212400$).
- **Fix (`--mode good`):** Using `np.random.SeedSequence([seed, rank])` gives each rank an independent RNG stream (`Hits = 15,707,282`, $\pi = 3.14145640$).
