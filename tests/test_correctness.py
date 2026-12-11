
# Correctness test suite maintained by @amerefat-debug
```[span_24](start_span)[span_24](end_span)
import argparse
import sys
from pathlib import Path
from mpi4py import MPI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "serial"))
sys.path.insert(0, str(ROOT / "src" / "distributed"))

from serial_pi import serial_monte_carlo_pi
from mc_pi_mpi import mpi_monte_carlo_pi


def main():
    parser = argparse.ArgumentParser(description="Correctness test between Serial and MPI")
    parser.add_argument("-n", "--samples", type=int, default=40_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["good", "buggy"], default="good")
    parser.add_argument("--tol", type=float, default=1e-9)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    serial_res = serial_monte_carlo_pi(args.samples, seed=args.seed) if rank == 0 else None
    mpi_res = mpi_monte_carlo_pi(args.samples, seed=args.seed, mode=args.mode)

    if rank == 0:
        pi_ser, hits_ser, t_ser = serial_res
        pi_mpi, hits_mpi, t_mpi = mpi_res
        diff = abs(pi_mpi - pi_ser)

        if size == 1 and args.mode == "good":
            passed = (hits_mpi == hits_ser) and (diff <= args.tol)
        else:
            passed = (0.0 <= pi_mpi <= 4.0) and (abs(pi_mpi - 3.141592653589793) < 0.05)

        status = "PASS" if passed else "FAIL"
        print(f"Correctness Check ({status}) | ranks={size}, samples={args.samples:,}, mode={args.mode}")
        print(f"Serial Pi: {pi_ser:.8f} (Hits={hits_ser:,}, Time={t_ser:.4f}s)")
        print(f"MPI    Pi: {pi_mpi:.8f} (Hits={hits_mpi:,}, Time={t_mpi:.4f}s)")
        print(f"Abs Diff vs Serial: {diff:.8f}")
        sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
