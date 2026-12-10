"""Explain the change between two compatible games, including their baselines."""
from .table import Game
from .summary import summarize


def contrast(before, after):
    if before.names != after.names or before.method != after.method:
        raise ValueError('comparison requires the same feature schema and semantics')
    old, new = before.require_complete(), after.require_complete()
    difference = Game(before.names, tuple(b - a for a, b in zip(old, new)),
                      tuple(map(min, before.support, after.support)), before.method,
                      before.predictions + after.predictions)
    return summarize(difference)
