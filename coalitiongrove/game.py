"""Evaluate exact feature games with explicit empirical conditioning semantics."""
from . import conditional, interventional
from .budget import Budget
from .reference import support
from .table import Game


def evaluate(model, instance, background, *, method='replacement', max_predictions=100000):
    if background.schema != model.schema:
        raise ValueError('model/reference schema mismatch')
    evaluator = {'replacement': interventional.values, 'conditional': conditional.values}.get(method)
    if evaluator is None:
        raise ValueError('unrecognized coalition semantics')
    budget = Budget(max_predictions)
    target = model.schema.normalize(instance)
    rows = tuple(evaluator(model, target, support(background), budget))
    values, coverages = zip(*rows)
    return Game(model.schema.names, values, coverages, method, budget.used)
