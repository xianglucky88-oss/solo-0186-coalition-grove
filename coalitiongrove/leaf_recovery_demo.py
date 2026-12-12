"""Offline demonstration of archived leaf-score recovery and batch planning."""
import json
from fractions import Fraction

from .leaf_recovery import (
    ArchiveRecord, PartialEnsemble, TestBatch,
    ValidationRow, build_edition, infer,
    partitioned_edition, plan_batches)
from .schema import Schema
from .tree import Leaf, Split


def _fraction(value):
    return str(value)


def demonstrate():
    schema = Schema(('x', 'y'))
    t0 = Split(0, 0, Leaf(Fraction(1)), Leaf(Fraction(7)))
    t1 = Split(1, 0, Leaf(Fraction(-2)), Leaf(Fraction(3)), missing_left=False)
    # Both right-hand leaves were lost during the migration.
    model = PartialEnsemble(
        schema, ((Fraction(2), t0), (Fraction(1), t1)),
        missing=frozenset({(0, 1), (1, 1)}), offset=Fraction(1, 2))

    high = (1, 1)
    side = (1, 0)
    other = (0, 1)
    retained_only = (0, 0)

    records = [
        ArchiveRecord('high-v1', 1, high, Fraction(35, 2)),
        ArchiveRecord('high-v1', 2, high, Fraction(35, 2)),  # identical re-report
        ArchiveRecord('withdrawn', 1, other, Fraction(9)),
        ArchiveRecord('withdrawn', 2, withdrawn=True),       # back to pending
    ]
    edition = build_edition(model, records)
    inferences = [infer(edition, row) for row in (high, side, other, retained_only)]
    if [item.status for item in inferences] != ['confirmed', 'pending', 'pending', 'direct']:
        raise ValueError('inference statuses do not match the exact evidence')

    batches = [
        TestBatch('batch-early', [side]),
        TestBatch('batch-cover', [side, other]),
        TestBatch('batch-late', [other]),
    ]
    validation = [ValidationRow(high), ValidationRow(side),
                  ValidationRow(other, declared_missing=True)]
    plan = plan_batches(edition, batches, validation)
    if not plan.feasible or plan.batch_ids != ('batch-cover',) or plan.billing_count != 1:
        raise ValueError('planner failed to choose the single covering batch')

    # Any repartition of the archive must reproduce the centralized edition.
    shard_a = records[:2]
    shard_b = records[2:]
    rebuilt = partitioned_edition(model, shard_b, shard_a)
    if rebuilt.system.rows != edition.system.rows:
        raise ValueError('repartitioned edition drifted from the centralized archive')

    return {
        'repair_required': edition.repair_required,
        'withdrawn_keys': sorted(edition.resolution.withdrawn_keys),
        'inferences': [
            {'identity': [str(value) for value in item.identity],
             'status': item.status,
             'score': None if item.score is None else _fraction(item.score)}
            for item in inferences],
        'plan': {
            'feasible': plan.feasible,
            'batch_ids': list(plan.batch_ids),
            'billing_count': plan.billing_count,
            'validation': [
                {'identity': [str(value) for value in report.identity],
                 'declared_missing': report.declared_missing,
                 'determined': report.determined}
                for report in plan.validation],
        },
        'repartition_aligned': True,
    }


if __name__ == '__main__':
    print(json.dumps(demonstrate(), ensure_ascii=False, indent=2))
