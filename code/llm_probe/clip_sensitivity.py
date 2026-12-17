"""Sensitivity of the Pythia probe to its clipping rule (Section 9.2).

The probe clips a prediction that falls outside the range of the demonstrated outputs by more than
the width of that range. This script rescores the stored answers with and without that rule. The
unclipped prediction is parsed again from the stored text of each answer, so no model is rerun.
It prints the final error ratios, the checkpoints at which the in-context score S is reliably
positive, the changes of S quoted in the text, and the comparison with copying the output of the
nearest demonstration. Intervals are 95% bootstrap intervals over the 200 shared tasks.

Usage (NumPy only, a few seconds): python3 clip_sensitivity.py
"""
import os

import numpy as np

import llm_probe as lp

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, K, N, BOOT = 2026, 10, 200, 10000


def load():
    """Arrays per (size, step), ordered by task, with clipped and unclipped predictions."""
    tasks = lp.make_tasks(N, K, SEED + K)
    lo = np.array([min(t['y']) for t in tasks])
    hi = np.array([max(t['y']) for t in tasks])
    span = hi - lo
    cells = {}
    for (size, step, _), rows in lp.load_results(os.path.join(HERE, 'results')).items():
        rows = sorted(rows, key=lambda r: r['id'])
        assert [r['yq'] for r in rows] == [t['yq'] for t in tasks], 'tasks do not match the results'
        parsed = [lp.parse(r['raw'], t) for r, t in zip(rows, tasks)]
        raw = np.array([r['ref_ctxmean'] if p is None else p for r, p in zip(rows, parsed)])
        clipped = np.array([r['pred'] for r in rows])
        assert np.allclose(np.clip(raw, lo - span, hi + span), clipped), 'clipping rule not reproduced'
        cells[size, step] = {'with clipping': clipped, 'without clipping': raw,
                             'share': np.mean([r['clipped'] for r in rows])}
    refs = {n: np.array([r[f'ref_{n}'] for r in rows]) for n in ('bayes', 'ctxmean', 'nn1')}
    return cells, refs, np.array([t['yq'] for t in tasks])


def main():
    cells, refs, y = load()
    sizes = [s for s in lp.SIZES if (s, 143000) in cells]
    steps = sorted({st for _, st in cells})
    e_bayes, e_mean, e_copy = ((refs[n] - y) ** 2 for n in ('bayes', 'ctxmean', 'nn1'))
    idx = np.random.default_rng(0).integers(0, N, (BOOT, N))
    b_bayes, b_mean = e_bayes[idx].mean(1), e_mean[idx].mean(1)

    def err(size, step, rule):
        return (cells[size, step][rule] - y) ** 2

    def score(e):
        return ((e_mean.mean() - e.mean()) / (e_mean.mean() - e_bayes.mean()),
                (b_mean - e[idx].mean(1)) / (b_mean - b_bayes))

    def ci(x):
        return '[{:+.2f}, {:+.2f}]'.format(*np.percentile(x, [2.5, 97.5]))

    print('share of answers clipped (rows: model, columns: checkpoint)')
    print('      ' + ''.join(f'{st:>8d}' for st in steps))
    for z in sizes:
        print(f'{z:6s}' + ''.join(f'{cells[z, st]["share"]:8.3f}' for st in steps))

    print(f'\ncopying the nearest demonstration: error ratio {e_copy.mean() / e_bayes.mean():.1f}')
    for rule in ('with clipping', 'without clipping'):
        print(f'\n== {rule} ==')
        for z in sizes:
            print(f'{z:6s}error ratio by checkpoint:' + ''.join(
                f'{err(z, st, rule).mean() / e_bayes.mean():8.1f}' for st in steps))
        print('      final S: ' + '   '.join(
            '{} {:+.2f} {}'.format(z, s, ci(b)) for z, (s, b) in
            ((z, score(err(z, 143000, rule))) for z in sizes)))
        for z in ('1b', '1.4b', '2.8b'):
            pos = [st for st in steps if np.percentile(score(err(z, st, rule))[1], 2.5) > 0]
            (s1, b1), (s0, b0) = score(err(z, 143000, rule)), score(err(z, 64000, rule))
            print(f'{z:6s}S interval above zero at {pos}; S(143000) - S(64000) = {s1 - s0:+.2f} {ci(b1 - b0)}')
        for a, b in ((8000, 64000), (64000, 143000)):
            (s1, b1), (s0, b0) = score(err('410m', b, rule)), score(err('410m', a, rule))
            print(f'410m  S({b}) - S({a}) = {s1 - s0:+.2f} {ci(b1 - b0)}')
        s1, b1 = score(err('1b', 143000, rule))
        for z in ('1.4b', '2.8b'):
            s2, b2 = score(err(z, 143000, rule))
            print(f'{z:6s}final S minus that of 1b: {s2 - s1:+.2f} {ci(b2 - b1)}')
        d = err('2.8b', 143000, rule) - e_copy
        print(f'2.8b  final squared error minus that of copying: {d.mean():+.1f} '
              '[{:+.1f}, {:+.1f}]'.format(*np.percentile(d[idx].mean(1), [2.5, 97.5])))
    c, r = cells['2.8b', 143000]['with clipping'], cells['2.8b', 143000]['without clipping']
    print('\n2.8b  final answers changed by clipping:', r[c != r].tolist())


if __name__ == '__main__':
    main()
