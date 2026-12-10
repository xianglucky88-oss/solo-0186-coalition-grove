"""Exact marginal-contribution average over feature insertion orders."""
from fractions import Fraction
from math import comb


def contributions(game):
    values = game.require_complete()
    width = len(game.names)
    weights = [Fraction(1, width * comb(width - 1, k)) for k in range(width)]
    return tuple(sum(weights[mask.bit_count()] * (values[mask | bit] - values[mask])
                     for mask in range(len(values)) if not mask & bit)
                 for j in range(width) for bit in (1 << j,))
