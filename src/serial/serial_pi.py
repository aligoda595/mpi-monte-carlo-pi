# Serial baseline implementation by @amerefat-debug
```[span_10](start_span)[span_10](end_span)
import argparse
import time
import numpy as np


def serial_monte_carlo_pi(num_samples: int, seed: int = 42, batch_size: int = 5_000_000):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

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


def main():
    parser = argparse.ArgumentParser(description="Serial Monte Carlo Pi estimation")
    parser.add_argument("-n", "--samples", type=int, default=40_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=5_000_000)
    args = parser.parse_args()

    pi_est, hits, elapsed = serial_monte_carlo_pi(
        args.samples, seed=args.seed, batch_size=args.batch_size
    )
    print(f"=== Serial Monte Carlo Pi (samples={args.samples:,}, seed={args.seed}) ===")
    print(f"Serial Pi Estimate: {pi_est:.8f} | Hits: {hits:,} | Time: {elapsed:.4f}s")


if __name__ == "__main__":
    main()
