"""Masked-input CPU float64 training: missing observations stay explicit.

A row is ``(identity, x, mask, target)`` where ``mask[k]`` is 0 (not observed)
or 1 (observed). A masked feature never enters forward or backward arithmetic,
so the number stored in its ``x`` slot is an irrelevant fill value: the same
observed set gives bit-identical results for every fill value.

Hidden units and the scalar output remain defined for every sample because the
bias terms do not depend on inputs. A fully missing sample therefore keeps a
deterministic output and still contributes through bias/output pathways; it is
neither dropped nor replaced by NaN. Gradient accumulation runs in original
sample order so microbatch boundaries cannot change the effective
contributions, only the chunk grouping reported back.
"""
import math
import random

from training import checked_result, initialize


def make_masked_sample(identity, values, target):
    """Build a row from values that may contain None; None means not observed."""
    x, mask = [], []
    for value in values:
        if value is None:
            x.append(0.0)
            mask.append(0)
        else:
            x.append(float(value))
            mask.append(1)
    return (identity, x, mask, float(target))


def sparse_sample(identity, pairs, d, target):
    """Build a row from (feature_index, value) pairs; unlisted features are missing."""
    x, mask = [0.0] * d, [0] * d
    for k, value in pairs:
        if type(k) is not int or not 0 <= k < d:
            raise ValueError('feature index out of range')
        x[k] = float(value)
        mask[k] = 1
    return (identity, x, mask, float(target))


def validate_masked(p, data, lr):
    d, h = p['inputs'], p['hidden']
    if any(type(n) is not int or n <= 0 for n in (d, h)):
        raise ValueError('positive integer dimensions required')
    if len(p['values']) != d * h + 2 * h + 1 or not all(map(math.isfinite, p['values'])):
        raise ValueError('invalid parameters')
    if not data or not math.isfinite(lr) or lr < 0:
        raise ValueError('invalid batch or learning rate')
    ids = set()
    for identity, x, mask, target in data:
        if identity in ids:
            raise ValueError('duplicate sample ID')
        ids.add(identity)
        if len(x) != d or len(mask) != d:
            raise ValueError('sample/mask shape mismatch')
        for bit in mask:
            if bit not in (0, 1):
                raise ValueError('mask entries must be 0 or 1')
        if not math.isfinite(target):
            raise ValueError('nonfinite target')
        for k, bit in enumerate(mask):
            value = x[k]
            if bit == 1 and not math.isfinite(value):
                raise ValueError('nonfinite observed feature')
            if bit == 0 and isinstance(value, float) and not math.isfinite(value):
                raise ValueError('nonfinite fill at missing position')


def masked_samples(count=129, inputs=8, seed=19, missing_probability=.25):
    """Deterministic masked workload; ratio 0/1 are fully observed/missing."""
    if not 0 <= missing_probability <= 1:
        raise ValueError('missing_probability must lie in [0, 1]')
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        values = [rng.uniform(-1, 1) for _ in range(inputs)]
        mask = [0 if rng.random() < missing_probability else 1 for _ in range(inputs)]
        rows.append((i, values, mask, math.sin(sum(values) / inputs)))
    return rows


def train_masked_step(p, data, microbatch=16, lr=.03):
    if type(microbatch) is not int or microbatch <= 0:
        raise ValueError('positive integer microbatch required')
    validate_masked(p, data, lr)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    grad = [0.] * len(w)
    outputs = []
    loss = 0.
    partitions = []
    masks_echo = []
    observed_counts = []
    fully_missing_ids = []
    feature_observations = [0] * d
    for begin in range(0, n, microbatch):
        chunk = data[begin:begin + microbatch]
        partitions.append([identity for identity, _, _, _ in chunk])
        activations = []
        for identity, x, mask, _ in chunk:
            masks_echo.append(list(mask))
            count = sum(mask)
            observed_counts.append(count)
            if count == 0:
                fully_missing_ids.append(identity)
            for k, bit in enumerate(mask):
                feature_observations[k] += bit
            hidden = []
            for j in range(h):
                z = w[d * h + j]
                for k in range(d):
                    if mask[k]:
                        z += w[j * d + k] * x[k]
                hidden.append(math.tanh(z))
            activations.append(hidden)
        for (identity, x, mask, target), a in zip(chunk, activations):
            pred = w[-1] + sum(w[d * h + h + j] * a[j] for j in range(h))
            outputs.append(pred)
            residual = pred - target
            loss += residual * residual / n
            dy = 2 * residual / n
            grad[-1] += dy
            for j in range(h):
                vj = w[d * h + h + j]
                grad[d * h + h + j] += dy * a[j]
                dz = dy * vj * (1 - a[j] * a[j])
                grad[d * h + j] += dz
                for k in range(d):
                    if mask[k]:
                        grad[j * d + k] += dz * x[k]
    result = {
        'loss': loss, 'outputs': outputs, 'gradients': grad,
        'parameters': [v - lr * g for v, g in zip(w, grad)],
        'sample_ids': [row[0] for row in data],
        'microbatches': partitions,
        'masks': masks_echo,
        'observed_counts': observed_counts,
        'fully_missing_ids': fully_missing_ids,
        'feature_observation_counts': feature_observations,
    }
    return checked_result(result)


def reference_masked_step(p, data, lr=.03):
    """Independent whole-batch scalar reference with columnwise fsum reduction."""
    validate_masked(p, data, lr)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    activations, out = [], []
    for _, x, mask, _ in data:
        row = []
        for j in range(h):
            z = w[d * h + j]
            for k in range(d):
                if mask[k]:
                    z += x[k] * w[j * d + k]
            row.append(math.tanh(z))
        activations.append(row)
        out.append(math.fsum(row[j] * w[d * h + h + j] for j in range(h)) + w[-1])
    dy = [2 * (out[i] - data[i][3]) / n for i in range(n)]
    dz = [[dy[i] * w[d * h + h + j] * (1 - activations[i][j] ** 2) for j in range(h)]
          for i in range(n)]
    grad = [math.fsum(dz[i][j] * data[i][1][k] for i in range(n) if data[i][2][k])
            for j in range(h) for k in range(d)]
    grad += [math.fsum(dz[i][j] for i in range(n)) for j in range(h)]
    grad += [math.fsum(dy[i] * activations[i][j] for i in range(n)) for j in range(h)]
    grad += [math.fsum(dy)]
    result = {
        'loss': math.fsum((out[i] - data[i][3]) ** 2 for i in range(n)) / n,
        'outputs': out, 'gradients': grad,
        'parameters': [v - lr * g for v, g in zip(w, grad)],
    }
    return checked_result(result)
