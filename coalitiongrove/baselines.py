"""Generate explicit contrasts between replacement and conditional expectations."""
from .game import evaluate
from .shapley import contributions


def semantics_gap(model, instance, background, max_predictions=100000):
    replacement = evaluate(model, instance, background, max_predictions=max_predictions)
    conditional = evaluate(model, instance, background, method='conditional', max_predictions=max_predictions)
    a, b = contributions(replacement), contributions(conditional)
    return tuple((key, left, right, right - left) for key, left, right in zip(replacement.names, a, b))
