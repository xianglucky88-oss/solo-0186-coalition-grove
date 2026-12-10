"""Unique pure coalition increments via Möbius inversion."""
from .transforms import mobius


def dividends(game):
    return mobius(game.require_complete(), len(game.names))
