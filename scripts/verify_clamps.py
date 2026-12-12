"""Targeted checks: shared leaf objects, missing routing and active clamps."""
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coalitiongrove import Ensemble, Leaf, Schema, Split
from coalitiongrove.calibration import (CalibrationBatch, CalibrationRow,
                                        CalibrationStats, build_stats)
from coalitiongrove.compression import DeploymentRejected, compress_model
from coalitiongrove.device import (DeployedModel, DeployedTree, DeviceSpec,
                                   clamp_value, leaf_position_at)
from coalitiongrove.device_audit import reconcile
from coalitiongrove.device_report import build_reports


def main():
    schema = Schema(('x', 'y'))
    # The same Leaf object is referenced twice; routing also relies on the
    # explicit missing-value direction of both splits.
    shared = Leaf(1)
    model = Ensemble(schema, (
        (1, Split(0, 0, shared, Split(1, 5, shared, Leaf(-2)))),
        (1, Split(1, 0, Leaf(1), Leaf(-1), missing_left=False)),
    ), offset=0)
    rows = [
        CalibrationRow('m1', (None, None), Fraction(2), ('c1',)),
        CalibrationRow('m2', (1, None), Fraction(5), ('c1', 'c2')),
        CalibrationRow('m3', (1, 6), Fraction(7), ('c2',)),
        CalibrationRow('m4', (0, 0), Fraction(3), ('c2',)),
    ]
    batch = CalibrationBatch(schema, rows)
    stats = build_stats(model, batch)
    assert CalibrationStats.from_record(stats.as_record()) == stats

    # Per-tree bands are tight enough that some unclamped accumulations would
    # leave the band, while a compliant grid assignment still exists.
    spec = DeviceSpec(Fraction(1), start=0, lower=-10, upper=10, leaf_budget=6,
                      tree_bounds=((-3, 3), (-4, 4)))
    result = compress_model(model, spec, stats)
    deployed = result.model
    assert result.verify()
    assert deployed.total_leaves <= 6

    # Independently replay the published device semantics, including clamps.
    clamp_events = 0
    for row in batch.positive_rows():
        accumulator = spec.start
        for index, tree in enumerate(deployed.trees):
            position = leaf_position_at(tree.root, row.values)
            raw = accumulator + spec.step * tree.coefficients[position]
            low, high = spec.bounds_for(index)
            accumulator = clamp_value(raw, low, high)
            if raw != accumulator:
                clamp_events += 1
            assert low <= accumulator <= high
        assert accumulator == deployed.score_normalized(row.values)
    print('observed clamp events:', clamp_events)

    # Missing-value direction and thresholds are preserved on retained splits.
    def split_records(node):
        if isinstance(node, Leaf):
            return ()
        return ((node.feature, node.threshold, node.missing_left),) + \
            split_records(node.left) + split_records(node.right)

    for index, (_, original_root) in enumerate(model.trees):
        original_records = split_records(original_root)
        for record in split_records(deployed.trees[index].root):
            assert record in original_records

    # Serialization preserves tree order, thresholds and grid coefficients.
    redeployed = DeployedModel.from_record(deployed.as_record())
    for row in batch.rows:
        assert redeployed.score(row.values) == deployed.score(row.values)
    records = deployed.as_record()
    for index, tree_record in enumerate(records['trees']):
        assert tree_record['origin_index'] == index

    # Reconciliation over the shared-leaf model is clean and mergeable.
    reports = build_reports(deployed, batch)
    first = reconcile(deployed, model,
                      CalibrationBatch(schema, rows[:2]), reports[:2])
    second = reconcile(deployed, model,
                       CalibrationBatch(schema, rows[2:]), reports[2:])
    whole = reconcile(deployed, model, batch, reports)
    merged = first.merge(second)
    assert not whole.quarantined
    assert merged.stats.cohort_device_means() == whole.stats.cohort_device_means()
    assert merged.stats.weighted_squared_error() == whole.stats.weighted_squared_error()
    for label, mean in whole.stats.cohort_device_means().items():
        assert mean == whole.stats.cohort_original_means()[label]

    # Deterministic clamp check independent of the optimizer: coefficients whose
    # raw accumulation leaves each per-tree band must be clamped at that tree.
    clamp_spec = DeviceSpec(
        Fraction(1), start=0, lower=-10, upper=10, leaf_budget=4,
        tree_bounds=((-2, 2), (-1, 1)))
    clamped_tree_0 = DeployedTree(
        0, Split(0, 0, Leaf(5), Leaf(-5)), (5, -5), Fraction(1))
    clamped_tree_1 = DeployedTree(
        1, Split(0, 0, Leaf(4), Leaf(-4)), (4, -4), Fraction(1))
    clamped_model = DeployedModel(
        schema, clamp_spec, (clamped_tree_0, clamped_tree_1))
    left_trace = clamped_model.trace_normalized((0,))
    right_trace = clamped_model.trace_normalized((1,))
    assert (left_trace.steps[0].score, left_trace.steps[1].score) == (2, 1)
    assert (right_trace.steps[0].score, right_trace.steps[1].score) == (-2, -1)
    assert clamp_value(Fraction(9), 0, 5) == 5
    assert clamp_value(Fraction(-9), 0, 5) == 0
    print('deterministic per-tree clamp semantics verified')

    # An over-tight leaf budget that cannot retain one leaf per tree is refused.
    starved = DeviceSpec(Fraction(1), 0, -10, 10, 1,
                         tree_bounds=((-3, 3), (-4, 4)))
    try:
        compress_model(model, starved, stats)
    except DeploymentRejected:
        print('leaf-starved contract refused')
    else:
        raise AssertionError('a model exceeding the leaf budget was deployed')
    print('shared-leaf, missing-route and clamp checks passed')


if __name__ == '__main__':
    main()
