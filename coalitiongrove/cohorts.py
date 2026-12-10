"""Construct valid cohort-specific reference distributions by row provenance."""
from .background import Background


def split_background(background):
    cohorts = {}
    for row in background.rows:
        if row.weight:
            cohorts.setdefault(row.cohort, []).append(row)
    return {cohort: Background(background.schema, rows) for cohort, rows in sorted(cohorts.items())}
