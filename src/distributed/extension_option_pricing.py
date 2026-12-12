# Option pricing MPI extension by @adhamaboelezz793-cell
# Extension: Distributed European Call Option Pricing (Monte Carlo + MPI)
import argparse
import math
import time
import numpy as np
from mpi4py import MPI


def mpi_european_call(num_paths: int, s0: float = 100.0, k: float = 105.0, r: float = 0.05, sigma: float = 0.2, t: float = 1.0, seed: int = 42, batch_size: int = 2_000_000):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    comm.Barrier()
    t0 = time.perf_counter()

    base_n = num_paths // size
    rem = num_paths % size
    local_n = base_n + (1 if rank < rem else 0)

    ss = np.random.SeedSequence([seed, rank, 999])
    rng = np.random.default_rng(ss)

    payoff_sum = 0.0
    remaining = local_n
    drift = (r - 0.5 * sigma * sigma) * t
    vol_sqrt_t = sigma * math.sqrt(t)
    discount = math.exp(-r * t)

    while remaining > 0:
        cur = min(batch_size, remaining)
        z = rng.standard_normal(size=cur)
        st = s0 * np.exp(drift + vol_sqrt_t * z)
        payoff = np.maximum(st - k, 0.0)
        payoff_sum += float(np.sum(payoff))
        remaining -= cur

    total_payoff = comm.reduce(payoff_sum, op=MPI.SUM, root=0)
    elapsed = time.perf_counter() - t0
    max_elapsed = comm.reduce(elapsed, op=MPI.MAX, root=0)

    if rank == 0:
        price = discount * (total_payoff / num_paths)
        return price, max_elapsed
    return None


def main():
    parser = argparse.ArgumentParser(description='Extension: MPI European Call Option Pricing')
    parser.add_argument('-n', '--paths', type=int, default=10_000_000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    res = mpi_european_call(args.paths, seed=args.seed)
    if rank == 0 and res is not None:
        price, elapsed = res
        print(f'=== Extension: MPI European Call (ranks={size}, paths={args.paths:,}) ===')
        print(f'Estimated Call Price: {price:.6f} | Time: {elapsed:.4f}s')


if __name__ == '__main__':
    main()
