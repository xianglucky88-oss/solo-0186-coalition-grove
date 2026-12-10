"""Construct the quotient game of a named feature partition."""
from .coalitions import masks, members
from .table import Game


def partition(names, groups):
    groups = tuple((group, tuple(keys)) for group, keys in groups)
    if not groups or len({g for g, _ in groups}) != len(groups) or any(not keys for _, keys in groups):
        raise ValueError('groups must have unique names and nonempty membership')
    flattened = tuple(k for _, keys in groups for k in keys)
    if sorted(flattened) != sorted(names):
        raise ValueError('groups must partition the model features')
    return tuple((group, sum(1 << names.index(k) for k in keys)) for group, keys in groups)


def grouped(game, groups):
    groups = partition(game.names, groups)
    keys = [sum(groups[i][1] for i in members(mask)) for mask in masks(len(groups))]
    return Game(tuple(name for name, _ in groups), tuple(game.values[k] for k in keys),
                tuple(game.support[k] for k in keys), game.method, game.predictions)
