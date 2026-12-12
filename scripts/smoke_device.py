"""Smoke test for the fixed-point deployment and reconciliation workflow."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fractions import Fraction

from coalitiongrove import Ensemble, Leaf, ReferenceRow, Schema, Split
from coalitiongrove.calibration import CalibrationBatch, CalibrationRow, CalibrationStats, build_stats
from coalitiongrove.compression import DeploymentRejected, compress_model
from coalitiongrove.device import DeviceSpec, DeployedModel
from coalitiongrove.device_audit import reconcile
from coalitiongrove.device_report import DeviceReport, build_report, build_reports


def main():
    schema = Schema(('x', 'y', 'z'))
    model = Ensemble(schema, (
        (1, Split(0, 0, Leaf(-2), Split(1, 0, Leaf(7), Leaf(5)))),
        (1, Split(2, 0, Leaf(3), Leaf(-11), missing_left=False)),
    ), offset=1)
    rows = [
        CalibrationRow('a', (0, 1, None), 2, ('east',)),
        CalibrationRow('b', (1, 0, 1), 3, ('west',)),
        CalibrationRow('c', (1, 1, 0), 5, ('east', 'vip')),
        CalibrationRow('d', (0, 0, None), 4, ('vip',)),
        CalibrationRow('zero', (1, 1, 1), 0, ('east',)),
    ]
    batch = CalibrationBatch(schema, rows)
    stats = build_stats(model, batch)
    # Round-trip the exchangeable record: no source rows on the wire.
    stats2 = CalibrationStats.from_record(stats.as_record())
    assert stats2 == stats

    spec = DeviceSpec(step=Fraction(1), start=1, lower=-20, upper=20,
                      leaf_budget=6)
    result = compress_model(model, spec, stats)
    deployed = result.model
    print('leaves:', result.total_leaves, 'wse:', result.weighted_squared_error)
    assert result.verify()
    for label in result.cohort_means:
        assert result.cohort_means[label] == result.original_cohort_means[label]

    # Record round trip and deterministic scoring across batch shapes.
    redeployed = DeployedModel.from_record(deployed.as_record())
    vectors = [row.values for row in batch.positive_rows()]
    singles = tuple(redeployed.score(v) for v in vectors)
    whole = redeployed.score_batch(vectors)
    split = (redeployed.score_batch(vectors[:2])
             + redeployed.score_batch(vectors[2:]))
    assert list(singles) == list(whole) == list(split)

    # Reconciliation: clean reports pass; tampered reports are quarantined.
    reports = list(build_reports(deployed, batch))
    good = reconcile(deployed, model, batch, reports)
    assert not good.quarantined
    assert set(good.accepted_keys) == {row.key for row in batch.rows}
    assert good.stats.weighted_squared_error() == result.weighted_squared_error
    assert good.stats.cohort_device_means() == result.cohort_means

    tampered = list(reports)
    from coalitiongrove.device_report import TreeReport
    bad_steps = list(reports[1].steps)
    bad_steps[0] = TreeReport(0, bad_steps[0].leaf_position,
                              bad_steps[0].coefficient, bad_steps[0].added,
                              bad_steps[0].score + 1)
    tampered[1] = DeviceReport('b', tuple(bad_steps), reports[1].final)
    tampered.append(DeviceReport('ghost', (), Fraction(0)))
    audited = reconcile(deployed, model, batch, tampered)
    reasons = audited.quarantine_reasons
    assert 'b' in reasons and reasons['b'][0] == 'intermediate accumulator score mismatch'
    assert 'ghost' in reasons
    # Quarantined rows never enter merged statistics.
    assert audited.stats.total_weight == good.stats.total_weight - batch.rows[1].weight

    # Mergeability of both statistics kinds in arbitrary arrival order.
    left = reconcile(deployed, model,
                     CalibrationBatch(schema, rows[:2]), build_reports(deployed, CalibrationBatch(schema, rows[:2])))
    right = reconcile(deployed, model,
                      CalibrationBatch(schema, rows[2:]), build_reports(deployed, CalibrationBatch(schema, rows[2:])))
    merged = right.merge(left)
    assert merged.stats.cohort_device_means() == good.stats.cohort_device_means()
    assert merged.stats.weighted_squared_error() == good.stats.weighted_squared_error()

    # Infeasible contract must be refused, not approximated.
    tight = DeviceSpec(step=Fraction(1), start=0, lower=0, upper=0, leaf_budget=6)
    try:
        compress_model(model, tight, stats)
    except DeploymentRejected:
        print('deployment correctly rejected for infeasible clamp contract')
    else:
        raise AssertionError('infeasible contract was deployed')
    print('smoke test passed')


if __name__ == '__main__':
    main()
