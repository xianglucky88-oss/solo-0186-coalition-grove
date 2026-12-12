"""End-to-end fixed-point deployment, station merge and post-deployment audit.

Run with ``python3 -m coalitiongrove.device_demo``.  The scenario uses two
overlapping cohorts, a leaf budget, a rational grid and per-tree clamp bands.
It prints the exact deployment record, the mergeable source-free statistics
exchanged between stations and the reconciled per-sample evidence.
"""
import json
from fractions import Fraction

from .calibration import CalibrationBatch, CalibrationRow, build_stats
from .compression import DeploymentRejected, compress_model
from .device import DeviceSpec
from .device_audit import reconcile
from .device_report import build_reports
from .ensemble import Ensemble
from .schema import Schema
from .tree import Leaf, Split


def run():
    schema = Schema(('turnover', 'tenure', 'region'))
    model = Ensemble(schema, (
        (Fraction(1), Split(0, 0, Leaf(-2), Split(1, 0, Leaf(7), Leaf(5)))),
        (Fraction(1), Split(2, 0, Leaf(3), Leaf(-11), missing_left=False)),
    ), offset=Fraction(1))
    east_rows = [
        CalibrationRow('east-1', (0, 1, None), Fraction(2), ('vip',)),
        CalibrationRow('east-2', (1, 1, 0), Fraction(5), ('vip', 'churn-risk')),
    ]
    west_rows = [
        CalibrationRow('west-1', (1, 0, 1), Fraction(3), ('churn-risk',)),
        CalibrationRow('west-2', (0, 0, None), Fraction(4), ('churn-risk',)),
        CalibrationRow('west-zero', (1, 1, 1), Fraction(0), ('vip',)),
    ]
    east = CalibrationBatch(schema, east_rows)
    west = CalibrationBatch(schema, west_rows)
    whole = CalibrationBatch(schema, east_rows + west_rows)

    spec = DeviceSpec(step=Fraction(1), start=1, lower=-12, upper=12,
                      leaf_budget=6)
    try:
        result = compress_model(model, spec, build_stats(model, whole))
    except DeploymentRejected as exc:
        return {'deployed': False, 'reason': str(exc)}
    deployed = result.model

    # Stations exchange only additive, source-free aggregates and merge them.
    east_stats = build_stats(model, east)
    west_stats = build_stats(model, west)
    pooled_stats = east_stats.merge(west_stats)
    assert pooled_stats.group_weight == build_stats(model, whole).group_weight

    # The same request scores identically whether run alone or in any batch.
    vectors = [row.values for row in whole.positive_rows()]
    assert deployed.score_batch(vectors) == tuple(deployed.score(v) for v in vectors)

    # Each station reconciles its own intake against its device reports.
    east_reports = build_reports(deployed, east)
    west_reports = build_reports(deployed, west)
    east_audit = reconcile(deployed, model, east, east_reports)
    west_audit = reconcile(deployed, model, west, west_reports)
    merged_audit = east_audit.merge(west_audit)
    assert not merged_audit.quarantined

    return {
        'deployed': True,
        'total_leaves': result.total_leaves,
        'leaf_budget': spec.leaf_budget,
        'weighted_squared_error': str(result.weighted_squared_error),
        'cohort_device_means': {label: str(value)
                                for label, value in result.cohort_means.items()},
        'cohort_original_means': {label: str(value)
                                  for label, value in
                                  result.original_cohort_means.items()},
        'exchange_record': json.loads(json.dumps(pooled_stats.as_record())),
        'reconciled_cohort_means': {
            label: str(value)
            for label, value in merged_audit.stats.cohort_device_means().items()},
        'reconciled_squared_error': str(merged_audit.stats.weighted_squared_error()),
        'sample_evidence': [
            {'key': row.key,
             'leaf_positions': [step.leaf_position for step in row.steps],
             'scores_after_each_tree': [str(step.score) for step in row.steps],
             'final': str(row.final)}
            for row in merged_audit.reconciled],
        'deployable_model': deployed.as_record(),
    }


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, ensure_ascii=False))
