"""Run a weighted reference comparison against the operational conditional game."""
import json
from fractions import Fraction

from .background import Background, ReferenceRow
from .batch_reference import conditional_batch_reference
from .ensemble import Ensemble
from .game import evaluate
from .schema import Schema
from .tree import Leaf, Split


def compare():
    schema = Schema(('supply', 'demand', 'region'))
    model = Ensemble(schema, (
        (Fraction(3, 7), Split(0, 0, Leaf(-2), Split(1, 0, Leaf(7), Leaf(5)))),
        (Fraction(-2, 3), Split(2, 0, Leaf(3), Leaf(-11), missing_left=False)),
    ), offset=Fraction(5, 13))
    background = Background(schema, (
        ReferenceRow('north', (0, 1, None), Fraction(3, 8)),
        ReferenceRow('west', (1, 0, 1), Fraction(1, 3)),
        ReferenceRow('south', (1, 1, 0), Fraction(5, 4)),
        ReferenceRow('east', (0, 1, None), Fraction(7, 4)),
        ReferenceRow('excluded', (0, 0, 1), 0),
    ))
    queries = (('observed', (0, 1, None)), ('unobserved', (0, 0, 1)),
               ('different-score', (1, 0, 1)), ('repeated', (0, 1, None)))
    reference = conditional_batch_reference(model, queries, background, max_predictions=4)
    if tuple(row.key for row in reference.samples) != tuple(key for key, _ in queries):
        raise ValueError('conditional batch changed sample identity or order')
    for (_, vector), row in zip(queries, reference.samples, strict=True):
        actual = evaluate(model, vector, background, method='conditional')
        support = tuple(mass / reference.total_weight for mass in row.support_mass)
        if actual.values != row.values or actual.support != support or actual.values[-1] != row.prediction:
            raise ValueError(f'conditional reference disagrees for {row.key}')
    return {
        'background_weight': reference.total_weight,
        'predictions': reference.predictions,
        'samples': [{
            'key': row.key,
            'prediction': row.prediction,
            'empty_mask_score': row.values[0],
            'full_mask_mass': row.support_mass[-1],
            'unsupported_partial_masks': sum(value is None for value in row.values),
        } for row in reference.samples],
    }


if __name__ == '__main__':
    print(json.dumps(compare(), default=str))
