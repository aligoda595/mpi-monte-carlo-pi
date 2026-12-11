# Benchmarking and speedup analysis by @Zii3d

import csv
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SERIAL_SCRIPT = ROOT / 'src' / 'serial' / 'serial_pi.py'
MPI_SCRIPT = ROOT / 'src' / 'distributed' / 'mc_pi_mpi.py'
OUT_CSV = ROOT / 'benchmarks' / 'results.csv'
OUT_PNG = ROOT / 'benchmarks' / 'speedup_chart.png'

def run_cmd(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return res.stdout

def parse_time(output: str) -> float:
    for line in output.splitlines():
        if 'Time:' in line:
            part = line.split('Time:')[1].strip().replace('s', '')
            return float(part)
    raise ValueError(f'Could not parse Time from output:\n{output}')

def main():
    python_exe = sys.executable
    samples = 40_000_000
    runs = 3
    worker_counts = [1, 2, 4]

    serial_times = []
    for _ in range(runs):
        out = run_cmd([python_exe, str(SERIAL_SCRIPT), '-n', str(samples)])
        serial_times.append(parse_time(out))
    serial_avg = float(np.mean(serial_times))

    rows = [{
        'config': 'Serial (1 proc)',
        'workers': 1,
        'run_1': round(serial_times[0], 4),
        'run_2': round(serial_times[1], 4),
        'run_3': round(serial_times[2], 4),
        'avg_time_s': round(serial_avg, 4),
        'speedup': 1.0,
        'efficiency': 1.0,
    }]

    for w in worker_counts:
        mpi_times = []
        for _ in range(runs):
            out = run_cmd(['mpiexec', '-n', str(w), python_exe, str(MPI_SCRIPT), '-n', str(samples), '--mode', 'good'])
            mpi_times.append(parse_time(out))
        avg_t = float(np.mean(mpi_times))
        speedup = serial_avg / avg_t if avg_t > 0 else 0.0
        efficiency = speedup / w if w > 0 else 0.0
        rows.append({
            'config': f'MPI ({w} ranks)',
            'workers': w,
            'run_1': round(mpi_times[0], 4),
            'run_2': round(mpi_times[1], 4),
            'run_3': round(mpi_times[2], 4),
            'avg_time_s': round(avg_t, 4),
            'speedup': round(speedup, 2),
            'efficiency': round(efficiency, 2),
        })

    with open(OUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['config', 'workers', 'run_1', 'run_2', 'run_3', 'avg_time_s', 'speedup', 'efficiency'])
        writer.writeheader()
        writer.writerows(rows)

    try:
        import matplotlib.pyplot as plt
        mpi_rows = [r for r in rows if r['config'].startswith('MPI')]
        xs = [r['workers'] for r in mpi_rows]
        ys = [r['speedup'] for r in mpi_rows]
        plt.figure(figsize=(7, 4.5))
        plt.plot(xs, ys, marker='o', linewidth=2, label='Actual Speedup vs Serial')
        plt.plot(xs, xs, linestyle='--', color='gray', label='Linear Ideal Speedup')
        plt.title(f'MPI Monte Carlo Pi Speedup (N={samples:,}, avg of {runs} runs)')
        plt.xlabel('Number of MPI Ranks / Workers')
        plt.ylabel('Speedup (T_serial / T_mpi)')
        plt.xticks(xs)
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT_PNG, dpi=200)
        print(f'Saved results to {OUT_CSV} and chart to {OUT_PNG}')
    except ImportError:
        print(f'Saved results to {OUT_CSV} (install matplotlib to also generate {OUT_PNG})')

if __name__ == '__main__':
    main()
