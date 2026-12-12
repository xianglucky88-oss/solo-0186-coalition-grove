"""Verify exact minimization when the best feasible model still has error.

The grid is deliberately coarse so no deployed model reproduces the original
rational scores exactly, yet the cohort mean constraints remain satisfiable.
The solver's nonzero weighted squared error must equal the brute-force optimum.
"""
import itertools
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coalitiongrove import Ensemble, Leaf, Schema, Split
from coalitiongrove.calibration import CalibrationBatch, CalibrationRow, build_stats
from coalitiongrove.compression import (_assign_grid_leaves, _grid_domain,
                                        _prunings, DeploymentRejected,
                                        compress_model)
from coalitiongrove.device import DeployedModel, DeployedTree, DeviceSpec, clamp_value


def brute_force(model, spec, stats):
    rows = [sig for sig, w in stats.group_weight.items() if w > 0]
    weights = [stats.group_weight[sig] for sig in rows]
    originals = [stats.group_original_sum[sig] / stats.group_weight[sig] for sig in rows]
    labels = tuple(sorted(label for label, w in stats.cohort_weight.items() if w > 0))
    options = [_prunings(root) for _, root in model.trees]
    best = None
    for structure_choice in itertools.product(*options):
        if sum(option[1] for option in structure_choice) > spec.leaf_budget:
            continue
        grids = []
        for index, (_, count, _) in enumerate(structure_choice):
            low, high = _grid_domain(spec, index)
            grids.append(list(range(low, high + 1)))
        for coefficient_choice in itertools.product(
                *[itertools.product(grid, repeat=count)
                  for grid, (_, count, _) in zip(grids, structure_choice)]):
            trees = []
            for index, ((root, _, mapping), coefficients) in enumerate(
                    zip(structure_choice, coefficient_choice)):
                trees.append(DeployedTree(
                    index, _assign_grid_leaves(root, coefficients, spec.step),
                    coefficients, spec.step))
            deployed = DeployedModel(model.schema, spec, tuple(trees))
            finals = []
            for signature in rows:
                accumulator = spec.start
                for index, tree in enumerate(deployed.trees):
                    position = structure_choice[index][2][signature[index]]
                    added = spec.step * tree.coefficients[position]
                    low, high = spec.bounds_for(index)
                    accumulator = clamp_value(accumulator + added, low, high)
                finals.append(accumulator)
            if any(sum(stats.cohort_group_weight.get((label, sig), 0) * final
                       for sig, final in zip(rows, finals))
                   != stats.cohort_original_sum[label] for label in labels):
                continue
            error = sum(weight * (final - original) ** 2
                        for weight, final, original in zip(weights, finals, originals))
            if best is None or error < best:
                best = error
    return best


def main():
    schema = Schema(('x',))
    model = Ensemble(schema, ((1, Split(0, 0, Leaf(Fraction(1, 3)),
                                        Leaf(Fraction(2, 3)))),), offset=0)
    rows = [
        CalibrationRow('lo', (0,), Fraction(3), ('all',)),
        CalibrationRow('hi', (1,), Fraction(3), ('all',)),
    ]
    batch = CalibrationBatch(schema, rows)
    stats = build_stats(model, batch)

    # Integer grid: thirds-valued originals cannot be reproduced exactly, but
    # the single cohort requires 3u + 3v = 3 (u + v = 1), which has integer
    # solutions.  Every feasible integer choice still has nonzero squared error.
    spec = DeviceSpec(Fraction(1), 0, -5, 5, 2)
    expected = brute_force(model, spec, stats)
    assert expected is not None and expected > 0
    result = compress_model(model, spec, stats)
    assert result.weighted_squared_error > 0
    assert result.weighted_squared_error == expected
    assert result.verify()
    print('nonzero optimum', result.weighted_squared_error,
          'matches brute force', expected)

    # A second case with two trees, per-tree clamps and an integer grid that
    # cannot reproduce the half-valued originals while the cohort stays
    # satisfiable.
    two_tree = Ensemble(schema, (
        (1, Split(0, 0, Leaf(Fraction(1, 2)), Leaf(Fraction(3, 2)))),
        (1, Split(0, 0, Leaf(Fraction(-1, 2)), Leaf(Fraction(1, 2)))),
    ), offset=0)
    half_rows = [
        CalibrationRow('lo', (0,), Fraction(4), ('all',)),
        CalibrationRow('hi', (1,), Fraction(4), ('all',)),
    ]
    half_batch = CalibrationBatch(schema, half_rows)
    stats2 = build_stats(two_tree, half_batch)
    spec2 = DeviceSpec(Fraction(1), 0, -8, 8, 4,
                       tree_bounds=((-6, 6), (-4, 4)))
    expected2 = brute_force(two_tree, spec2, stats2)
    if expected2 is None:
        try:
            compress_model(two_tree, spec2, stats2)
        except DeploymentRejected:
            print('two-tree case infeasible on both sides, refused')
        else:
            raise AssertionError('solver invented a solution')
    else:
        result2 = compress_model(two_tree, spec2, stats2)
        assert result2.weighted_squared_error == expected2
        assert result2.verify()
        print('two-tree nonzero optimum', result2.weighted_squared_error,
              'matches brute force', expected2)
    print('nonzero-error minimization verified')


if __name__ == '__main__':
    main()
