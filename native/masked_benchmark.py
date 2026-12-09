"""Masked-training evidence across missing ratios; writes a browser-readable JSON."""
import argparse
import hashlib
import json
import math
import platform
import statistics
import time
import tracemalloc
from pathlib import Path

from masked import masked_samples, reference_masked_step, train_masked_step
from training import initialize


def perturb_fills(data, rng_seed):
    """Return the same rows with arbitrary finite fills at missing slots."""
    import random
    rng = random.Random(rng_seed)
    shifted = []
    for identity, x, mask, target in data:
        shifted.append((identity,
                        [v if bit else rng.uniform(-1e6, 1e6) for v, bit in zip(x, mask)],
                        mask, target))
    return shifted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=257)
    parser.add_argument('--microbatch', type=int, default=16)
    parser.add_argument('--repeat', type=int, default=7)
    parser.add_argument('--output', default='public/masked-benchmark.json')
    args = parser.parse_args()
    if args.samples <= 1 or args.microbatch <= 0 or args.repeat < 3:
        parser.error('samples (>1), positive microbatch and at least three repetitions required')
    p = initialize()
    ratios = (0.0, .1, .25, .5, .75, 1.0)
    workloads = {r: masked_samples(args.samples, seed=19, missing_probability=r) for r in ratios}
    reference = {r: reference_masked_step(p, rows) for r, rows in workloads.items()}
    ratio_reports = {}
    for ratio, rows in workloads.items():
        run = lambda: train_masked_step(p, rows, args.microbatch)
        run()
        times = []
        for _ in range(args.repeat):
            start = time.perf_counter_ns()
            result = run()
            times.append((time.perf_counter_ns() - start) / 1e6)
        peaks = []
        for _ in range(args.repeat):
            tracemalloc.start()
            run()
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peaks.append(peak)
        errors = {key: max(abs(a - b) for a, b in zip(result[key], reference[ratio][key]))
                  for key in ('outputs', 'gradients', 'parameters')}
        # A second workload that differs only in fill values must match bit-for-bit.
        refilled = perturb_fills(rows, rng_seed=101)
        refill_result = train_masked_step(p, refilled, args.microbatch)
        fill_drift = {key: max(abs(a - b) for a, b in zip(result[key], refill_result[key]))
                      for key in ('outputs', 'gradients', 'parameters')}
        actual_missing = sum(p['inputs'] - c for c in result['observed_counts'])
        actual_slots = args.samples * len(result['masks'][0])
        ratio_reports[str(ratio)] = {
            'wall_ms': times, 'median_wall_ms': statistics.median(times),
            'python_traced_peak_bytes': max(peaks),
            'python_traced_peak_samples_bytes': peaks,
            'reference_max_abs_error': errors,
            'fill_value_max_drift': fill_drift,
            'observed_feature_slots': sum(result['observed_counts']),
            'missing_feature_slots': actual_missing,
            'total_feature_slots': actual_slots,
            'observed_missing_ratio': actual_missing / actual_slots,
            'fully_missing_sample_count': len(result['fully_missing_ids']),
        }
    dense_peak = ratio_reports['0.0']['python_traced_peak_bytes']
    for entry in ratio_reports.values():
        entry['peak_ratio_vs_fully_observed'] = entry['python_traced_peak_bytes'] / dense_peak
    # Hard guard: full masking must not inflate the allocation footprint materially.
    assert ratio_reports['1.0']['peak_ratio_vs_fully_observed'] <= 1.25
    report = {
        'schema': 1,
        'engine': 'Python standard library CPU float64, explicit-mask dense tanh + linear, synchronous SGD',
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        'machine': platform.machine()},
        'workload': {'samples': args.samples, 'inputs': 8, 'hidden': 12,
                     'microbatch': args.microbatch, 'seed_parameters': 7,
                     'seed_samples': 19, 'learning_rate': .03,
                     'configured_missing_probabilities': list(ratios)},
        'memory_scope': 'Python allocations of one train_masked_step including returned masks; excludes interpreter, input and initial parameters; measured separately from wall clock',
        'ratio_reports': ratio_reports,
        'fully_missing_output': train_masked_step(
            p, masked_samples(4, seed=19, missing_probability=1.0), args.microbatch)['outputs'],
        'source_sha256': {name: hashlib.sha256(
            Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('training.py', 'masked.py', 'masked_benchmark.py')},
    }
    if not all(math.isfinite(v) for entry in ratio_reports.values()
               for errors in (entry['reference_max_abs_error'], entry['fill_value_max_drift'])
               for v in errors.values()):
        raise RuntimeError('masked benchmark produced nonfinite comparisons')
    if max(entry['reference_max_abs_error']['gradients'] for entry in ratio_reports.values()) > 1e-12:
        raise RuntimeError('masked reference mismatch')
    if max(max(entry['fill_value_max_drift'].values()) for entry in ratio_reports.values()) != 0.0:
        raise RuntimeError('fill values leaked into masked computation')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'ratio_reports'}, indent=2))
    print('ratio peaks (bytes):',
          {r: e['python_traced_peak_bytes'] for r, e in ratio_reports.items()})


if __name__ == '__main__':
    main()
