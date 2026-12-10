"""Adjust reference mass by explicit row identity while preserving support rules."""
from .background import Background, ReferenceRow
from .values import number


def reweight(background, factors):
    if set(factors).difference(r.key for r in background.rows):
        raise ValueError('unknown reference row')
    rows = []
    for row in background.rows:
        factor = number(factors.get(row.key, 1))
        if factor < 0:
            raise ValueError('negative reference multiplier')
        rows.append(ReferenceRow(row.key, row.values, row.weight * factor, row.cohort))
    return Background(background.schema, rows)
