import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class MaskedBenchmarkTests(unittest.TestCase):
    def test_report_covers_missing_ratio_sweep_and_invariants(self):
        script = Path(__file__).with_name('masked_benchmark.py')
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'masked.json'
            run = subprocess.run([
                sys.executable, str(script), '--samples', '17', '--microbatch', '4',
                '--repeat', '3', '--output', str(output),
            ], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(output.read_text())
        ratios = report['ratio_reports']
        self.assertEqual(list(ratios), ['0.0', '0.1', '0.25', '0.5', '0.75', '1.0'])
        for ratio, entry in ratios.items():
            self.assertEqual(len(entry['wall_ms']), 3)
            self.assertGreater(entry['python_traced_peak_bytes'], 0)
            self.assertLessEqual(max(entry['reference_max_abs_error'].values()), 1e-12)
            # Fill values at missing slots must not leak into any numeric result.
            self.assertEqual(max(entry['fill_value_max_drift'].values()), 0.0)
            self.assertEqual(entry['observed_feature_slots'] + entry['missing_feature_slots'],
                             entry['total_feature_slots'])
        self.assertEqual(ratios['0.0']['missing_feature_slots'], 0)
        self.assertEqual(ratios['1.0']['observed_feature_slots'], 0)
        self.assertEqual(ratios['1.0']['fully_missing_sample_count'], 17)
        # Resource guard: extra missing markers do not grow allocation materially.
        self.assertLessEqual(ratios['1.0']['peak_ratio_vs_fully_observed'], 1.25)
        self.assertEqual(len({*report['fully_missing_output']}), 1)
        self.assertIn('masked.py', report['source_sha256'])
        self.assertIn('masked_benchmark.py', report['source_sha256'])


if __name__ == '__main__':
    unittest.main()
