"""Allocate quotient contributions inside partitions without changing group totals."""
from fractions import Fraction
from math import comb
from .coalitions import members, subsets
from .groups import partition


def within_groups(game, groups):
    game.require_complete()
    parts = partition(game.names, groups)
    scores = game.values
    result = [Fraction()] * len(game.names)
    for g, (_, own) in enumerate(parts):
        others = ((1 << len(parts)) - 1) ^ (1 << g)
        count = own.bit_count()
        for chosen_groups in subsets(others):
            outside = sum(parts[i][1] for i in members(chosen_groups))
            group_weight = Fraction(1, len(parts) * comb(len(parts)-1, chosen_groups.bit_count()))
            for i in members(own):
                for inside in subsets(own ^ (1 << i)):
                    weight = group_weight / (count * comb(count-1, inside.bit_count()))
                    mask = outside | inside
                    result[i] += weight * (scores[mask | (1 << i)] - scores[mask])
    return tuple(result)
