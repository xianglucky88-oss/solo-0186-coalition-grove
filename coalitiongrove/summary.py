"""Represent one explanation relative to its precisely defined empty coalition."""
from dataclasses import dataclass
from .shapley import contributions


@dataclass(frozen=True)
class Explanation:
    method: str
    baseline: object
    prediction: object
    effects: tuple
    minimum_nonempty_support: object
    predictions: int


def summarize(game):
    scores = game.require_complete()
    return Explanation(game.method, scores[0], scores[-1], tuple(zip(game.names, contributions(game))),
                       min(game.support[1:]), game.predictions)
