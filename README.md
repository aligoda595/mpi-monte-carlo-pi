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
## Our Extension: Distributed European Call Option Pricing

To demonstrate the versatility of parallel Monte Carlo methods beyond estimating $\pi$, we extended the MPI cluster to price **European Call Options** under the Black-Scholes geometric Brownian motion model (`src/distributed/extension_option_pricing.py`).

- **How it works:** Each MPI rank simulates an independent batch of asset price paths $S_T = S_0 \exp\left((r - \frac{1}
- {2}\sigma^2)T + \sigma\sqrt{T}Z\right)$ using independent RNG streams (`SeedSequence`), computes the discounted payoff $e^{-rT}\max(S_T - K, 0)$, and aggregates the results via `MPI.COMM_WORLD.reduce` to estimate the option fair value and standard error.
- **How to run:**
  ```bash
  docker compose run --rm mpi-cluster mpiexec --allow-run-as-root -n 4 python3 src/distributed/extension_option_pricing.py

## Demo & Showcase
- **Documentation & Demo (`@adhamaboelezz793-cell`):** Project documentation review, demo walkthrough, and LinkedIn showcase.
