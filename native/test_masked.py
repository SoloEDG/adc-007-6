import math
import tracemalloc
import unittest

from masked import (make_masked_sample, masked_samples, reference_masked_step,
                    sparse_sample, train_masked_step)
from training import initialize, reference_step, samples


class MaskedKernelTests(unittest.TestCase):
    def test_hand_calculated_missing_oracle_and_traceability(self):
        # d=h=1, W=0, b1=0, V=2, b2=1: tanh(0)=0 and derivative=1.
        p = {'inputs': 1, 'hidden': 1, 'values': [0., 0., 2., 1.]}
        data = [(0, [3.], [1], 0.), (1, [0.], [0], 0.)]
        r = train_masked_step(p, data, microbatch=1, lr=.25)
        # Fully missing sample still evaluates through biases: pred=b2=1.
        self.assertEqual(r['loss'], 1.)
        self.assertEqual(r['outputs'], [1., 1.])
        # W only sees the observed x=3 contribution (dz=2): 2*3=6, not 2*(3+0).
        self.assertEqual(r['gradients'], [6., 4., 0., 2.])
        self.assertEqual(r['parameters'], [-1.5, -1., 2., .5])
        self.assertEqual(r['sample_ids'], [0, 1])
        self.assertEqual(r['microbatches'], [[0], [1]])
        self.assertEqual(r['masks'], [[1], [0]])
        self.assertEqual(r['observed_counts'], [1, 0])
        self.assertEqual(r['fully_missing_ids'], [1])
        self.assertEqual(r['feature_observation_counts'], [1])
        self.assertEqual(p['values'], [0., 0., 2., 1.])  # inputs untouched

    def test_fill_values_at_missing_slots_are_bitwise_irrelevant(self):
        p = {'inputs': 1, 'hidden': 1, 'values': [0., 0., 2., 1.]}
        baseline = train_masked_step(
            p, [(0, [3.], [1], 0.), (1, [0.], [0], 0.)], microbatch=1, lr=.25)
        for fill in (0.0, 999.0, -1e100, 3.141592653589793):
            shifted = train_masked_step(
                p, [(0, [3.], [1], 0.), (1, [fill], [0], 0.)],
                microbatch=2, lr=.25)  # different microbatch boundary as well
            for key in ('loss', 'outputs', 'gradients', 'parameters'):
                self.assertEqual(baseline[key], shifted[key])
        # None is the canonical missing marker and must behave identically.
        via_none = train_masked_step(
            p, [make_masked_sample(0, [3.], 0.), make_masked_sample(1, [None], 0.)], 1, .25)
        self.assertEqual(via_none['masks'], [[1], [0]])
        for key in ('loss', 'outputs', 'gradients', 'parameters'):
            self.assertEqual(baseline[key], via_none[key])

    def test_microbatch_boundaries_do_not_change_contributions(self):
        p = initialize(3, 5, 7)
        data = masked_samples(13, 3, seed=11, missing_probability=.4)
        reference = reference_masked_step(p, data, .03)
        first = train_masked_step(p, data, 1, .03)
        for size in (2, 3, 5, 13, 27):
            r = train_masked_step(p, data, size, .03)
            # Same fixed summation order: boundaries must not move a single bit.
            for key in ('loss', 'outputs', 'gradients', 'parameters'):
                self.assertEqual(first[key], r[key])
            self.assertEqual(sum(map(len, r['microbatches'])), 13)
            self.assertAlmostEqual(r['loss'], reference['loss'], places=12)
            for key in ('outputs', 'gradients', 'parameters'):
                for got, want in zip(r[key], reference[key]):
                    self.assertAlmostEqual(got, want, places=12)

    def test_permutation_preserves_sample_output_identity(self):
        p = initialize(4, 6, 3)
        data = masked_samples(17, 4, seed=8, missing_probability=.35)
        forward = train_masked_step(p, data, 3, 0)
        permutation = [7, 0, 13, 2, 16, 9, 1, 11, 4, 15, 6, 10, 3, 12, 5, 14, 8]
        shuffled = [data[i] for i in permutation]
        backward = train_masked_step(p, shuffled, 5, 0)
        outputs_by_id = dict(zip(forward['sample_ids'], forward['outputs']))
        masks_by_id = dict(zip(forward['sample_ids'], forward['masks']))
        for identity, output, mask in zip(backward['sample_ids'], backward['outputs'], backward['masks']):
            self.assertEqual(output, outputs_by_id[identity])  # exact per-sample identity
            self.assertEqual(mask, masks_by_id[identity])
        for got, want in zip(backward['gradients'], forward['gradients']):
            self.assertAlmostEqual(got, want, places=13)

    def test_fully_missing_samples_have_explicit_well_defined_result(self):
        p = {'inputs': 2, 'hidden': 2, 'values': [0.5, -0.5, 0.25, 0.25, 0.1, -0.2, 0.4, 0.4, 1.0]}
        data = [(i, [1e9, -1e9], [0, 0], 0.3) for i in range(3)]
        r = train_masked_step(p, data, microbatch=2, lr=.1)
        self.assertEqual(r['fully_missing_ids'], [0, 1, 2])
        self.assertEqual(r['observed_counts'], [0, 0, 0])
        self.assertEqual(r['feature_observation_counts'], [0, 0])
        self.assertTrue(all(math.isfinite(v) for v in r['outputs']))
        self.assertEqual(len(set(r['outputs'])), 1)  # bias-only path is deterministic
        # No input-weight gradient can exist without a single observation.
        d, h = 2, 2
        for j in range(h):
            for k in range(d):
                self.assertEqual(r['gradients'][j * d + k], 0.)

    def test_mixed_missing_ratios_and_contribution_ranges(self):
        d, n = 5, 24
        data = masked_samples(n - 2, d, seed=4, missing_probability=.45)
        # Explicitly anchor the ratio extremes inside the same batch.
        values = [0.25] * d
        data.append((n - 2, values, [0] * d, 0.0))
        data.append((n - 1, values, [1] * d, 0.0))
        counts = [sum(mask) for _, _, mask, _ in data]
        self.assertIn(0, counts)   # anchored fully missing
        self.assertIn(d, counts)   # anchored fully observed
        self.assertTrue(all(0 <= c <= d for c in counts))
        p = initialize(d, 7, 2)
        r = train_masked_step(p, data, 4, .03)
        self.assertTrue(all(0 <= c <= n for c in r['feature_observation_counts']))
        self.assertEqual(sum(r['observed_counts']), sum(r['feature_observation_counts']))
        self.assertEqual(len(r['fully_missing_ids']), counts.count(0))
        reference = reference_masked_step(p, data, .03)
        for got, want in zip(r['outputs'], reference['outputs']):
            self.assertAlmostEqual(got, want, places=13)
        for got, want in zip(r['gradients'], reference['gradients']):
            self.assertAlmostEqual(got, want, places=12)

    def test_unobserved_columns_have_zero_gradient_and_true_zero_stays_observed(self):
        p = initialize(3, 4, 5)
        d, h = 3, 4
        data = [
            (0, [0.0, 7.0, 1.0], [1, 1, 0], 1.0),   # true zero observed on column 0
            (1, [9.0, 0.0, 2.0], [0, 1, 0], 0.0),   # columns 0 and 2 missing with fills
            (2, [0.0, 3.0, 4.0], [1, 1, 0], 0.5),
        ]
        r = train_masked_step(p, data, 2, 0)
        for j in range(h):
            self.assertEqual(r['gradients'][j * d + 2], 0.)  # never observed column
            self.assertNotEqual(r['gradients'][j * d + 1], 0.)
        # Observation counts separate a real zero from a missing slot.
        self.assertEqual(r['feature_observation_counts'], [2, 3, 0])

    def test_same_values_with_different_masks_have_different_output_identity(self):
        p = {'inputs': 2, 'hidden': 1, 'values': [1., 1., 0., 2., 1.]}
        observed = (0, [0.5, 0.5], [1, 1], 0.)
        masked = (1, [0.5, 0.5], [1, 0], 0.)
        r = train_masked_step(p, [observed, masked], 2, 0)
        self.assertNotEqual(r['outputs'][0], r['outputs'][1])
        self.assertEqual(r['masks'], [[1, 1], [1, 0]])
        self.assertAlmostEqual(r['outputs'][0], 2 * math.tanh(1.0) + 1, places=15)
        self.assertAlmostEqual(r['outputs'][1], 2 * math.tanh(0.5) + 1, places=15)
        # Sparse construction reproduces the same mask; its zero fill differs
        # from 0.5 deliberately, yet the output identity must be unchanged.
        sparse_row = sparse_sample(1, [(0, 0.5)], 2, 0.)
        self.assertEqual(sparse_row[2], masked[2])
        sparse_result = train_masked_step(p, [observed, sparse_row], 2, 0)
        self.assertEqual(sparse_result['outputs'][1], r['outputs'][1])

    def test_all_present_masks_match_dense_reference(self):
        p = initialize(4, 6, 9)
        dense = samples(15, 4, seed=6)
        masked = [(i, x, [1] * 4, y) for i, x, y in dense]
        r = train_masked_step(p, masked, 4, .03)
        expected = reference_step(p, dense, .03)
        self.assertAlmostEqual(r['loss'], expected['loss'], places=13)
        for key in ('outputs', 'gradients', 'parameters'):
            for got, want in zip(r[key], expected[key]):
                self.assertAlmostEqual(got, want, places=12)
        self.assertEqual(r['fully_missing_ids'], [])
        self.assertEqual(r['feature_observation_counts'], [15] * 4)

    def test_finite_difference_gradients_including_masked_slots(self):
        p = initialize(3, 4, 2)
        data = masked_samples(9, 3, seed=1, missing_probability=.4)
        g = reference_masked_step(p, data, 0)['gradients']
        for i in range(len(p['values'])):
            plus = {**p, 'values': p['values'].copy()}
            minus = {**p, 'values': p['values'].copy()}
            plus['values'][i] += 1e-6
            minus['values'][i] -= 1e-6
            d = (reference_masked_step(plus, data, 0)['loss']
                 - reference_masked_step(minus, data, 0)['loss']) / 2e-6
            self.assertAlmostEqual(g[i], d, places=8)

    def test_invalid_masks_fill_values_and_metadata_are_rejected(self):
        p = initialize(2, 3, 1)
        good = [(0, [1., 2.], [1, 1], 0.)]
        for bad in (
            [(0, [1., 2.], [1, 2], 0.)],                 # illegal mask bit
            [(0, [1., 2.], [1], 0.)],                    # mask shape mismatch
            [(0, [float('nan'), 2.], [1, 1], 0.)],       # nonfinite observed
            [(0, [float('nan'), 2.], [0, 1], 0.)],       # nonfinite fill at missing slot
            [(0, [1., 2.], [1, 1], float('inf'))],       # nonfinite target
            good + good,                                 # duplicate ID
            [],                                          # empty batch
        ):
            with self.assertRaises(ValueError):
                train_masked_step(p, bad, 1, .01)
        for size in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                train_masked_step(p, good, size, .01)
        with self.assertRaises(ValueError):
            sparse_sample(0, [(5, 1.0)], 2, 0.)
        self.assertEqual(make_masked_sample(0, [None, 2.], 1.),
                         (0, [0.0, 2.0], [0, 1], 1.0))

    def test_mask_resource_footprint_does_not_grow_with_missing_ratio(self):
        p = initialize(8, 12, 7)
        dense_rows = samples(256, 8, seed=5)
        dense = [(i, x, [1] * 8, y) for i, x, y in dense_rows]
        sparse = masked_samples(256, 8, seed=5, missing_probability=.9)
        # Mask storage is one fixed-width row per sample regardless of ratio.
        self.assertEqual({len(mask) for _, _, mask, _ in sparse}, {8})
        self.assertEqual({len(mask) for _, _, mask, _ in dense}, {8})

        def peak(rows):
            tracemalloc.start()
            train_masked_step(p, rows, 16)
            _, traced_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return traced_peak

        dense_peak, sparse_peak = peak(dense), peak(sparse)
        self.assertGreater(dense_peak, 0)
        # Identical allocation shapes: extra missing markers must not scale memory.
        self.assertLessEqual(sparse_peak, dense_peak * 1.25 + 4096)


if __name__ == '__main__':
    unittest.main()
