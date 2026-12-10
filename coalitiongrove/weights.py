"""Exact probability normalization for empirical reference masses."""
from .values import number


def normalize(weights):
    weights = tuple(map(number, weights))
    if not weights or min(weights) < 0 or sum(weights) <= 0:
        raise ValueError('weights must be nonnegative with positive sum')
    total = sum(weights)
    return tuple(x / total for x in weights)
