"""Score multiple instances under one fixed reference distribution."""
from .game import evaluate
from .summary import summarize


def batch(model, instances, background, *, method='replacement', max_predictions=100000):
    remaining = max_predictions
    results = []
    for instance in instances:
        game = evaluate(model, instance, background, method=method, max_predictions=remaining)
        remaining -= game.predictions
        results.append(summarize(game))
    return tuple(results)
