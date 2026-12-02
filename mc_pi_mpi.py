import argparse
import time
import numpy as np
from mpi4py import MPI


def serial_monte_carlo_pi(num_samples: int, seed: int = 42):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    batch_size = 5_000_000
    inside = 0
    remaining = num_samples

    while remaining > 0:
        cur = min(batch_size, remaining)
        x = rng.uniform(-1.0, 1.0, size=cur)
        y = rng.uniform(-1.0, 1.0, size=cur)
        inside += int(np.count_nonzero(x * x + y * y <= 1.0))
        remaining -= cur

    pi_est = 4.0 * inside / num_samples
    elapsed = time.perf_counter() - t0
    return pi_est, inside, elapsed


def mpi_monte_carlo_pi(num_samples: int, seed: int = 42, mode: str = "good"):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    comm.Barrier()
    t0 = time.perf_counter()

    base_n = num_samples // size
    rem = num_samples % size
    local_n = base_n + (1 if rank < rem else 0)

    if mode == "buggy":
        rng = np.random.default_rng(seed)
    else:
        ss = np.random.SeedSequence([seed, rank])
        rng = np.random.default_rng(ss)

    batch_size = 5_000_000
    local_inside = 0
    remaining = local_n

    while remaining > 0:
        cur = min(batch_size, remaining)
        x = rng.uniform(-1.0, 1.0, size=cur)
        y = rng.uniform(-1.0, 1.0, size=cur)
        local_inside += int(np.count_nonzero(x * x + y * y <= 1.0))
        remaining -= cur

    total_inside = comm.reduce(local_inside, op=MPI.SUM, root=0)
    elapsed = time.perf_counter() - t0
    max_elapsed = comm.reduce(elapsed, op=MPI.MAX, root=0)

    if rank == 0:
        pi_est = 4.0 * total_inside / num_samples
        return pi_est, total_inside, max_elapsed
    return None


def main():
    parser = argparse.ArgumentParser(description="Monte Carlo Pi estimation with MPI")
    parser.add_argument("-n", "--samples", type=int, default=40_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["good", "buggy"], default="good")
    parser.add_argument("--skip-serial", action="store_true")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    serial_res = None
    if rank == 0 and not args.skip_serial:
        serial_res = serial_monte_carlo_pi(args.samples, seed=args.seed)

    mpi_res = mpi_monte_carlo_pi(args.samples, seed=args.seed, mode=args.mode)

    if rank == 0:
        pi_mpi, hits_mpi, t_mpi = mpi_res
        print(f"=== MPI Monte Carlo Pi (ranks={size}, samples={args.samples:,}, mode={args.mode}) ===")
        print(f"MPI Pi Estimate : {pi_mpi:.8f} | Hits: {hits_mpi:,} | Time: {t_mpi:.4f}s")

        if serial_res is not None:
            pi_ser, hits_ser, t_ser = serial_res
            speedup = t_ser / t_mpi if t_mpi > 0 else 0.0
            print(f"Serial Pi (Ref) : {pi_ser:.8f} | Hits: {hits_ser:,} | Time: {t_ser:.4f}s")
            print(f"Abs Diff vs Ref : {abs(pi_mpi - pi_ser):.8f}")
            print(f"Speedup vs Ser. : {speedup:.2f}x")


if __name__ == "__main__":
    main()
