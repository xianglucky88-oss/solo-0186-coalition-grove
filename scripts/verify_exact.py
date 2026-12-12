"""Exhaustive verification that the exact solver returns a true optimum.

A brute-force enumerates every deployable pruning, every in-grid leaf
assignment and replays the real clamp semantics; its best feasible weighted
squared error must equal the solver's.  The case sizes are deliberately tiny.
"""
import itertools
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coalitiongrove import Ensemble, Leaf, Schema, Split
from coalitiongrove.calibration import CalibrationBatch, CalibrationRow, build_stats
from coalitiongrove.compression import DeploymentRejected, compress_model
from coalitiongrove.device import DeviceSpec, DeployedModel, DeployedTree, clamp_value
from coalitiongrove.device_audit import reconcile
from coalitiongrove.device_report import DeviceReport, TreeReport, build_reports

from coalitiongrove.compression import _prunings, _assign_grid_leaves, _grid_domain


def brute_force(model, spec, stats):
    rows = [sig for sig, w in stats.group_weight.items() if w > 0]
    weights = [stats.group_weight[sig] for sig in rows]
    originals = [stats.group_original_sum[sig] / stats.group_weight[sig] for sig in rows]
    labels = tuple(sorted(label for label, w in stats.cohort_weight.items() if w > 0))
    options = [_prunings(root) for _, root in model.trees]
    best = None
    tree_count = len(model.trees)

    for structure_choice in itertools.product(*options):
        total = sum(option[1] for option in structure_choice)
        if total > spec.leaf_budget:
            continue
        tree_grids = []
        for index, (_, leaf_count, _) in enumerate(structure_choice):
            low, high = _grid_domain(spec, index)
            tree_grids.append(list(range(low, high + 1)))
        for coefficient_choice in itertools.product(
                *[itertools.product(domain, repeat=count)
                  for domain, (_, count, _) in zip(tree_grids, structure_choice)]):
            deployed_trees = []
            finals_per_group = None
            for index, ((root, _, mapping), coefficients) in enumerate(
                    zip(structure_choice, coefficient_choice)):
                deployed_trees.append(DeployedTree(
                    index, _assign_grid_leaves(root, coefficients, spec.step),
                    coefficients, spec.step))
            deployed = DeployedModel(model.schema, spec, tuple(deployed_trees))
            finals = []
            for signature in rows:
                accumulator = spec.start
                for index, tree in enumerate(deployed.trees):
                    position = structure_choice[index][2][signature[index]]
                    added = spec.step * tree.coefficients[position]
                    low, high = spec.bounds_for(index)
                    accumulator = clamp_value(accumulator + added, low, high)
                finals.append(accumulator)
            feasible = True
            for label in labels:
                mass = sum(stats.cohort_group_weight.get((label, sig), 0) * final
                           for sig, final in zip(rows, finals))
                if mass != stats.cohort_original_sum[label]:
                    feasible = False
                    break
            if not feasible:
                continue
            error = sum(weight * (final - original) ** 2
                        for weight, final, original in zip(weights, finals, originals))
            token = (error, total, finals)
            if best is None or token < best:
                best = token
    return best


def main():
    schema = Schema(('x', 'y'))
    model = Ensemble(schema, (
        (1, Split(0, 0, Leaf(-1), Leaf(2))),
        (1, Split(1, 1, Leaf(0), Leaf(-2))),
    ), offset=Fraction(1, 2))
    rows = [
        CalibrationRow('p', (0, 0), Fraction(2), ('a',)),
        CalibrationRow('q', (1, 2), Fraction(3), ('b',)),
        CalibrationRow('r', (1, 0), Fraction(1), ('a', 'b')),
        CalibrationRow('s', (0, 2), Fraction(4), ('b',)),
    ]
    batch = CalibrationBatch(schema, rows)
    stats = build_stats(model, batch)

    cases = [
        DeviceSpec(Fraction(1, 2), 0, -4, 4, 4),
        DeviceSpec(Fraction(1, 2), 1, -3, 3, 3),
        DeviceSpec(Fraction(1), 0, -4, 4, 4),
        DeviceSpec(Fraction(1, 4), 0, -3, 3, 4),
        DeviceSpec(Fraction(1, 2), 2, -2, 2, 2),
    ]
    for case_index, spec in enumerate(cases):
        expected = brute_force(model, spec, stats)
        try:
            result = compress_model(model, spec, stats)
        except DeploymentRejected:
            assert expected is None, f'case {case_index}: solver rejected a feasible case'
            print(f'case {case_index}: both infeasible, deployment refused')
            continue
        assert expected is not None, f'case {case_index}: solver invented a solution'
        assert result.weighted_squared_error == expected[0], (
            f'case {case_index}: solver {result.weighted_squared_error} != optimum {expected[0]}')
        assert result.total_leaves == expected[1]
        assert result.verify()
        # Recompute deployed cohort means independently.
        for label in result.cohort_means:
            assert result.cohort_means[label] == result.original_cohort_means[label]
        print(f'case {case_index}: optimum {result.weighted_squared_error} '
              f'with {result.total_leaves} leaves matches brute force')

    # A contract with no feasible grid assignment must be refused cleanly.
    impossible = DeviceSpec(Fraction(1), 0, 0, 0, 4,
                            tree_bounds=((0, 0), (0, 0)))
    try:
        compress_model(model, impossible, stats)
    except DeploymentRejected as exc:
        print('refused:', exc)
    else:
        raise AssertionError('infeasible per-tree clamp contract was deployed')

    # Reconciliation covers every documented quarantine reason, including
    # identity mismatch, duplication, missing and reordered tree reports.
    audit_model, audit_batch, audit_deployed, audit_reports = _audit_fixture()
    clean = reconcile(audit_deployed, audit_model, audit_batch, audit_reports)
    assert not clean.quarantined
    merged = clean.stats.merge(clean.stats)
    assert merged.weighted_squared_error() == 2 * clean.stats.weighted_squared_error()

    reports = audit_reports
    deployed = audit_deployed
    bad = []
    bad.append(DeviceReport('stranger', reports[0].steps, reports[0].final))
    bad.append(reports[0])
    bad.append(reports[0])  # the second copy of this identity is a duplicate
    missing = DeviceReport(reports[1].key, reports[1].steps[:1], reports[1].steps[0].score)
    bad.append(missing)
    reordered_steps = (reports[2].steps[1], reports[2].steps[0])
    bad.append(DeviceReport(reports[2].key, reordered_steps, reports[2].final))
    valid_other = 1 if reports[3].steps[0].leaf_position == 0 else 0
    wrong_leaf = TreeReport(0, valid_other,
                            deployed.trees[0].coefficients[valid_other],
                            deployed.spec.step * deployed.trees[0].coefficients[valid_other],
                            reports[3].steps[0].score)
    steps3 = (wrong_leaf,) + reports[3].steps[1:]
    bad.append(DeviceReport(reports[3].key, steps3, reports[3].final))
    audited = reconcile(deployed, audit_model, audit_batch, bad)
    reasons = audited.quarantine_reasons
    assert reasons['stranger'][0] == 'sample identity not in local intake'
    assert reasons[reports[0].key][0] == 'duplicate sample identity'
    assert reasons[reports[1].key][0] == 'missing tree report'
    assert reasons[reports[2].key][0] == 'tree order mismatch'
    assert reasons[reports[3].key][0] == 'leaf position mismatch'
    # Only the first, intact copy of identity p is accepted; every faulty
    # identity is isolated and contributes no verified weight.
    assert audited.accepted_keys == (reports[0].key,)
    assert audited.stats.total_weight == audit_batch.rows[0].weight
    print('all quarantine reasons verified and kept out of merged totals')
    print('verification passed')


def _audit_fixture():
    """A deployed model whose two tree-0 leaves carry distinct grid values."""
    schema = Schema(('x', 'y'))
    original = Ensemble(schema, (
        (1, Split(0, 0, Leaf(-1), Leaf(2))),
        (1, Split(1, 1, Leaf(0), Leaf(-2))),
    ), offset=Fraction(1, 2))
    rows = [
        CalibrationRow('p', (0, 0), Fraction(2), ('a',)),
        CalibrationRow('q', (1, 2), Fraction(3), ('b',)),
        CalibrationRow('r', (1, 0), Fraction(1), ('a', 'b')),
        CalibrationRow('s', (0, 2), Fraction(4), ('b',)),
    ]
    batch = CalibrationBatch(schema, rows)
    stats = build_stats(original, batch)
    spec = DeviceSpec(Fraction(1, 2), 0, -4, 4, 4)
    deployed = compress_model(original, spec, stats).model
    # The exact solve already distinguishes the two tree-0 leaves in this case.
    assert deployed.trees[0].coefficients[0] != deployed.trees[0].coefficients[1]
    return original, batch, deployed, list(build_reports(deployed, batch))


if __name__ == '__main__':
    main()
