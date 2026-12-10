"""Compose game evaluation with an exact per-instance explanation."""
from .game import evaluate
from .summary import summarize


def explain(model, instance, background, **settings):
    return summarize(evaluate(model, instance, background, **settings))
