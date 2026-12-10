"""Pool equally exposed conditional cohorts for a fixed dispatch."""
from dataclasses import dataclass
from fractions import Fraction

from .shard_intake import collect
from .shard_report import Estimate


@dataclass(frozen=True)
class PooledBatch:
    batch: str
    total_weight: Fraction
    estimates: tuple


def _check(row, size):
    if len(row.values) != size or len(row.support) != size:
        raise ValueError('worker coalition width mismatch')
    if row.support[0] != 1 or any(not 0 <= support <= 1 for support in row.support):
        raise ValueError('invalid normalized support')
    if row.values[-1] != row.prediction:
        raise ValueError('full coalition must preserve the prediction')
    if any((value is None) != (support == 0)
           for value, support in zip(row.values[:-1], row.support[:-1])):
        raise ValueError('conditional value disagrees with the reported support')


def pool(dispatch, reports):
    """Return exact results when conditional exposure is uniform across cohorts."""
    ordered = collect(dispatch, reports)
    weights = tuple(report.weight for report in ordered)
    if any(weight <= 0 for weight in weights):
        raise ValueError('shard weight must be positive')
    total = sum(weights)
    shares = tuple(weight / total for weight in weights)
    size = 1 << len(dispatch.features)
    result = []
    for estimates in zip(*(report.estimates for report in ordered), strict=True):
        first = estimates[0]
        for row in estimates:
            _check(row, size)
            if row.prediction != first.prediction:
                raise ValueError(f'prediction mismatch for {first.key}')
            if row.support != first.support:
                raise ValueError(f'conditional exposure differs for {first.key}')
        values = tuple(None if first.values[mask] is None else
                       sum(share * row.values[mask] for share, row in zip(shares, estimates))
                       for mask in range(size))
        result.append(Estimate(first.key, first.prediction, values, first.support))
    return PooledBatch(dispatch.batch, total, tuple(result))
