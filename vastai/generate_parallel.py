"""
Parallelized VV-ECMO Dataset Generation for Vast.ai

Runs multiple patients simultaneously using multiprocessing.
On a 32-core machine, generates 5000 patients ~8x faster than single-core.

Usage:
    python3 generate_parallel.py --n-samples 5000 --workers 32
    python3 generate_parallel.py --n-samples 5000 --workers 16 --output data/ecmo_5000.csv
"""

import sys
import os
import argparse
import random
import numpy as np
import pandas as pd
import multiprocessing as mp
from multiprocessing import Pool, Manager
from datetime import datetime
import time

def generate_worker(args):
    """Worker function - generates one patient. Runs in a separate process.

    All imports are inside this function because mp.set_start_method('spawn')
    creates fresh Python interpreters for workers — module-level sys.path
    changes in the parent process do NOT carry over.
    """
    import sys
    import os
    import random
    import numpy as np

    # Set up Pulse and generation paths inside the worker
    for _p in [
        '/root/pulse-build/install/bin',
        '/root/pulse-build/Innerbuild/src/python',
        '/root/pulse-source/src/python',
        '/root/ecmo-generation',
    ]:
        if os.path.exists(_p) and _p not in sys.path:
            sys.path.insert(0, _p)

    # Pulse looks for substances/, patients/, etc. relative to cwd
    pulse_bin = '/root/pulse-build/install/bin'
    if os.path.exists(pulse_bin):
        os.chdir(pulse_bin)

    from generate_labeled_dataset import (
        generate_single_example,
        flatten_example_to_row,
        PulseSimulator,
    )

    patient_idx, seed = args
    random.seed(seed)
    np.random.seed(seed)

    try:
        patient_id = f"VV_{patient_idx+1:04d}"
        simulator = PulseSimulator()
        example = generate_single_example(patient_id, simulator)
        row = flatten_example_to_row(example)
        return row, None
    except Exception as e:
        return None, f"Patient {patient_idx} failed: {str(e)}"


def generate_parallel(n_samples: int, n_workers: int, output_path: str, seed: int = 42, start: int = 0):
    """
    Generate n_samples patients using n_workers parallel processes.

    Args:
        n_samples:   Total number of patients to generate
        n_workers:   Number of parallel workers (should match CPU cores)
        output_path: Path to save CSV
        seed:        Base random seed (each worker gets seed + patient_idx)
        start:       Starting patient index (for splitting across machines)
    """

    print("=" * 60)
    print("  VV-ECMO PARALLEL DATA GENERATION")
    print("=" * 60)
    print(f"  Patients:  {n_samples} (indices {start}–{start + n_samples - 1})")
    print(f"  Workers:   {n_workers}")
    print(f"  Output:    {output_path}")
    print(f"  Started:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    # Build argument list: (patient_index, unique_seed)
    args_list = [(start + i, seed + start + i) for i in range(n_samples)]

    # Track progress
    success_count = 0
    failure_count = 0
    rows = []
    start_time = time.time()

    print(f"\nGenerating {n_samples} patients with {n_workers} workers...\n")

    with Pool(processes=n_workers) as pool:
        for i, (row, error) in enumerate(pool.imap_unordered(generate_worker, args_list), 1):

            if error:
                failure_count += 1
                print(f"  [{i}/{n_samples}] ERROR: {error}")
            elif row is not None:
                rows.append(row)
                outcome = "SUCCESS" if row.get('weaning_success') == 1 else "FAILURE"
                reason = f" - {row.get('failure_reason', '')}" if outcome == "FAILURE" else ""
                if outcome == "SUCCESS":
                    success_count += 1
                else:
                    failure_count += 1
                print(f"  [{i}/{n_samples}] {row.get('patient_id', f'patient_{i}')}: {outcome}{reason}")

            # Save checkpoint every 100 patients
            if i % 100 == 0 and rows:
                elapsed = time.time() - start_time
                rate = i / elapsed
                remaining = (n_samples - i) / rate if rate > 0 else 0
                print(f"\n  --- Checkpoint {i}/{n_samples} ---")
                print(f"  Elapsed: {elapsed/60:.1f} min | Rate: {rate:.1f} patients/min")
                print(f"  ETA: {remaining/60:.1f} min remaining")
                print(f"  Success: {success_count} | Failure: {failure_count}\n")

                # Save intermediate results
                checkpoint_path = output_path.replace('.csv', f'_checkpoint_{i}.csv')
                df_checkpoint = pd.DataFrame(rows)
                df_checkpoint.to_csv(checkpoint_path, index=False)
                print(f"  Checkpoint saved: {checkpoint_path}\n")

    # ── Final save ────────────────────────────────────────────────────────────
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False)

        elapsed = time.time() - start_time
        total = success_count + failure_count

        print("\n" + "=" * 60)
        print("  GENERATION COMPLETE")
        print("=" * 60)
        print(f"  Total patients:    {total}")
        print(f"  Successes:         {success_count} ({success_count/total*100:.1f}%)")
        print(f"  Failures:          {failure_count} ({failure_count/total*100:.1f}%)")
        print(f"  Errors (skipped):  {n_samples - total}")
        print(f"  Total time:        {elapsed/60:.1f} minutes")
        print(f"  Rate:              {total/elapsed*60:.0f} patients/hour")
        print(f"  Output saved:      {output_path}")
        print(f"  Shape:             {df.shape}")
        print("=" * 60)

        # Clean up checkpoint files
        for i in range(100, n_samples, 100):
            checkpoint = output_path.replace('.csv', f'_checkpoint_{i}.csv')
            if os.path.exists(checkpoint):
                os.remove(checkpoint)
        print("\nCheckpoint files cleaned up.")
    else:
        print("\nNo data generated. Check errors above.")


def main():
    parser = argparse.ArgumentParser(description='Parallel VV-ECMO dataset generation')
    parser.add_argument('--n-samples', type=int, default=5000,
                        help='Number of patients to generate (default: 5000)')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of parallel workers (default: all CPU cores)')
    parser.add_argument('--output', type=str,
                        default='/root/ecmo-generation/data/vv_ecmo_weaning.csv',
                        help='Output CSV path')
    parser.add_argument('--seed', type=int, default=42,
                        help='Base random seed')
    parser.add_argument('--start', type=int, default=0,
                        help='Starting patient index (default: 0)')

    args = parser.parse_args()

    # Default to all available cores
    n_workers = args.workers or mp.cpu_count()

    print(f"System has {mp.cpu_count()} CPU cores. Using {n_workers} workers.")

    generate_parallel(
        n_samples=args.n_samples,
        n_workers=n_workers,
        output_path=args.output,
        seed=args.seed,
        start=args.start
    )


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)  # Required for Pulse thread safety
    main()
