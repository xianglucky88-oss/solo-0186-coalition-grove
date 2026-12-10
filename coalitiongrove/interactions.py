"""Symmetric pair interactions with diagonals carrying remaining main effects."""
from fractions import Fraction
from math import comb
from .shapley import contributions


def interactions(game):
    scores = game.require_complete()
    width = len(game.names)
    phi = contributions(game)
    result = [[Fraction() for _ in phi] for _ in phi]
    for i in range(width):
        for j in range(i + 1, width):
            left, right = 1 << i, 1 << j
            pair = left | right
            total = Fraction()
            for mask, value in enumerate(scores):
                if mask & pair:
                    continue
                weight = Fraction(1, 2 * (width - 1) * comb(width - 2, mask.bit_count()))
                total += weight * (scores[mask | pair] - scores[mask | left] - scores[mask | right] + value)
            result[i][j] = result[j][i] = total
    for i in range(width):
        result[i][i] = phi[i] - sum(result[i])
    return tuple(map(tuple, result))
