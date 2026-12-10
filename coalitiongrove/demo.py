"""Small offline explanations with exact rational reconciliation."""
from fractions import Fraction
import sys
from . import Background, Ensemble, Leaf, ReferenceRow, Schema, Split, evaluate, explain, sparse_explain
from .baselines import semantics_gap
from .budget import WorkLimit
from .cohorts import split_background
from .contrast import contrast
from .counterfactual import best_change
from .coverage import unsupported
from .flatten import per_tree
from .groups import grouped
from .interactions import interactions
from .owen import within_groups
from .replicate import batch
from .reweight import reweight
from .stability import stability
from .summary import summarize
from .verify import verify


def run(name):
    schema = Schema(('width', 'grade', 'age'))
    root = Split(0, 0, Leaf(1), Split(1, 0, Leaf(4), Leaf(10)))
    model = Ensemble(schema, ((1, root), (1, Split(2, 0, Leaf(-1), Leaf(3), False))), 2)
    background = Background(schema, [ReferenceRow('a', (0, 0, None), 2, 'east'),
                                    ReferenceRow('b', (1, 1, 1), 2, 'west'),
                                    ReferenceRow('c', (1, 0, 0), 1, 'east')])
    instance = (1, 1, 1)
    original = evaluate(model, instance, background)
    if name == 'interaction':
        summary = summarize(original)
        matrix = interactions(original)
        assert verify(original, summary, matrix) and matrix[0][1] != 0
        offset, paths = per_tree(model, instance)
        assert offset + sum(path[0] for path in paths) == summary.prediction
        print(summary, matrix)
    elif name == 'groups':
        groups = [('profile', ('width', 'grade')), ('time', ('age',))]
        result = summarize(grouped(original, groups))
        effects = within_groups(original, groups)
        assert result.effects[0][1] == effects[0] + effects[1] and result.effects[1][1] == effects[2]
        print(result, effects)
    elif name == 'conditional':
        gap = semantics_gap(model, instance, background)
        assert any(row[-1] for row in gap) and sum(row[-1] for row in gap) == 0
        gaps = unsupported(evaluate(model, (0, 1, 1), background, method='conditional'))
        assert ('width', 'grade') in gaps
        print(gap, gaps)
    elif name == 'contrast':
        changed = evaluate(model, instance, reweight(background, {'a': 3}))
        delta = contrast(original, changed)
        assert delta.prediction == 0 and delta.baseline != 0
        cohorts = split_background(background)
        views = [explain(model, instance, cohort) for cohort in cohorts.values()]
        print(delta, stability(views))
    elif name == 'counterfactual':
        change = best_change(model, (0, 0, 0), background, 10)
        assert model.predict(change.values) >= 10 and change.feature_count == 2
        print(change)
    elif name == 'budget':
        views = batch(model, [instance, (0, 0, 0)], background)
        assert len(views) == 2 and views[0].prediction == 15 and views[1].baseline == Fraction(47, 5)
        try:
            batch(model, [instance, instance], background, max_predictions=1)
        except WorkLimit:
            print('prediction limit enforced')
        else:
            raise AssertionError('budget was ignored')
    elif name == 'sparse':
        schema = Schema(('x', 'y'))
        root = Split(0, 0, Split(1, 0, Leaf(3), Leaf(5)), Leaf(-1))
        forest = Ensemble(schema, ((2, root),))
        rows = Background(schema, (ReferenceRow('a', (0, 0), 3), ReferenceRow('b', (1, 1))))
        sparse = sparse_explain(forest, (0, 1), rows)
        dense = evaluate(forest, (0, 1), rows)
        assert tuple(sparse.score(i) for i in range(4)) == dense.values
        assert sparse.interactions == interactions(dense)
        print(sparse.dividends)
    else:
        raise ValueError(name)


if __name__ == '__main__':
    run(sys.argv[1])
