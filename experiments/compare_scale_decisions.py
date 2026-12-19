"""Compare OR / AND combinations using existing development error logs.

Run beside scale_threshold_results.csv and scale_threshold_errors.csv:
    python compare_scale_decisions.py
No image processing, dataset access, or test-set evaluation is performed.
"""

import csv
from pathlib import Path

RESULTS = Path('scale_threshold_results.csv')
ERRORS = Path('scale_threshold_errors.csv')
BASELINE = 'Baseline radius 7'


def metrics(fp, fn, positives, negatives):
    """Reconstruct image-level classification counts and metrics."""
    tp, tn = positives - fn, negatives - fp
    return {
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'accuracy': (tp + tn) / (positives + negatives),
        'precision': tp / (tp + fp) if tp + fp else 0.0,
        'recall': tp / positives if positives else 0.0,
        'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def compare(results_path=RESULTS, errors_path=ERRORS):
    with results_path.open(newline='', encoding='utf-8-sig') as f:
        summary = {row['name']: row for row in csv.DictReader(f)}
    if BASELINE not in summary:
        raise ValueError('Missing baseline in the full development results.')

    baseline = summary[BASELINE]
    positives = int(baseline['tp']) + int(baseline['fn'])
    negatives = int(baseline['tn']) + int(baseline['fp'])
    if (positives, negatives) != (37, 242):
        raise ValueError('Expected the full development split (37 defective, 242 normal).')

    # The error log identifies all wrong predictions for each configuration.
    errors = {name: {'FP': set(), 'FN': set()} for name in summary}
    with errors_path.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            errors[row['configuration']][row['error']].add(row['image'])

    for name, row in summary.items():
        if (int(row['tp']) + int(row['fn']), int(row['tn']) + int(row['fp'])) != (positives, negatives):
            raise ValueError(f'Inconsistent dataset counts: {name}')
        for kind in ('FP', 'FN'):
            if len(errors[name][kind]) != int(row[kind.lower()]):
                raise ValueError(f'Error log count mismatch: {name} {kind}')

    base_fp, base_fn = errors[BASELINE]['FP'], errors[BASELINE]['FN']
    ranking = [{'rule': BASELINE, **metrics(len(base_fp), len(base_fn), positives, negatives)}]

    for name, err in errors.items():
        if not name.startswith('Radius 10 high='):
            continue
        # OR accepts the image if either detector predicts a defect.
        # FP: either detector raises a false alarm. FN: both miss the defect.
        ranking.append({'rule': f'Radius 7 OR {name}',
                        **metrics(len(base_fp | err['FP']), len(base_fn & err['FN']), positives, negatives)})

        # AND accepts the image only if both detectors predict a defect.
        # FP: both raise a false alarm. FN: either misses the defect.
        ranking.append({'rule': f'Radius 7 AND {name}',
                        **metrics(len(base_fp & err['FP']), len(base_fn | err['FN']), positives, negatives)})

        print(f'\n{name}')
        print('Baseline missed defects recovered:', len(base_fn - err['FN']))
        print('Baseline correct detections lost by radius 10 alone:', len(err['FN'] - base_fn))
        print('New false alarms relative to baseline:', len(err['FP'] - base_fp))
        print('Baseline false alarms avoided by radius 10 alone:', len(base_fp - err['FP']))

    ranking.sort(key=lambda row: row['f1'], reverse=True)
    print('\n=== CLASSIFICATION FUSION RANKING (DEVELOPMENT ONLY) ===')
    for row in ranking:
        print(f"{row['rule']} | P={row['precision']:.2%} | R={row['recall']:.2%} | "
              f"F1={row['f1']:.2%} | FP={row['fp']} | FN={row['fn']}")

    output = Path('scale_fusion_decisions.csv')
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(ranking[0]))
        writer.writeheader()
        writer.writerows(ranking)
    print(f'\nSaved {output}. These are image-level decisions only; mask IoU is not evaluated.')
    return ranking


if __name__ == '__main__':
    compare()
