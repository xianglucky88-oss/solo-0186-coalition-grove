"""A normalized background view with no zero-weight pseudo-support."""
from .weights import normalize


def support(background):
    rows = tuple(row for row in background.rows if row.weight > 0)
    return tuple(zip(rows, normalize(row.weight for row in rows)))
