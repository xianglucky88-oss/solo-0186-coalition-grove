"""Edge-case checks for archived leaf-score recovery."""
import sys

sys.path.insert(0, '/workspace')

from fractions import Fraction

from coalitiongrove.leaf_recovery import (
    ArchiveRecord, EditionConflict, PartialEnsemble, TestBatch,
    ValidationRow, build_edition, infer, plan_batches, resolve_archive)
from coalitiongrove.schema import Schema
from coalitiongrove.tree import Leaf, Split


def test_empty_validation_needs_no_batch():
    schema = Schema(('x',))
    root = Split(0, 0, Leaf(1), Leaf(2))
    model = PartialEnsemble(schema, ((1, root),), missing=frozenset({(0, 1)}))
    edition = build_edition(model, [])
    plan = plan_batches(edition, [TestBatch('B', [(1,)])], [])
    assert plan.feasible and plan.batch_ids == () and plan.billing_count == 0


def test_no_missing_leaves_is_always_direct():
    schema = Schema(('x',))
    root = Split(0, 0, Leaf(Fraction(1)), Leaf(Fraction(2)))
    model = PartialEnsemble(schema, ((Fraction(3), root),), offset=Fraction(5))
    edition = build_edition(model, [])
    result = infer(edition, (1,))
    assert result.status == 'direct' and result.score == 3 * 2 + 5
    plan = plan_batches(edition, [], [ValidationRow((0,)), ValidationRow((1,))])
    assert plan.feasible and plan.batch_ids == ()


def test_contradictory_totals_park_edition():
    schema = Schema(('x',))
    root = Split(0, 0, Leaf(1), Leaf(2))
    model = PartialEnsemble(schema, ((1, root),), missing=frozenset({(0, 1)}))
    edition = build_edition(model, [
        ArchiveRecord('a', 1, (1,), 10),
        ArchiveRecord('b', 1, (1,), 11),
    ])
    assert edition.repair_required
    assert infer(edition, (0,)).status == 'direct'
    assert infer(edition, (1,)).status == 'pending'
    # A parked edition cannot be rescued by buying more batches: span planning
    # still reports coverage, but inference must never confirm inferred scores.
    plan = plan_batches(edition, [TestBatch('B', [(1,)])], [ValidationRow((1,))])
    assert plan.feasible, 'span planning is independent of the contradictory RHS'
    assert infer(edition, (1,)).status == 'pending'


def test_archive_conflict_raises_and_lists_key():
    records = [
        ArchiveRecord('k', 2, (1,), 10),
        ArchiveRecord('k', 2, (0,), 11),
        ArchiveRecord('k', 1, (1,), 10),
    ]
    try:
        resolve_archive(records)
    except EditionConflict as exc:
        assert exc.conflicts[0][0] == 'k'
    else:
        raise AssertionError('different highest-version payloads must conflict')


def test_invalid_inputs_are_rejected():
    schema = Schema(('x',))
    root = Split(0, 0, Leaf(1), Leaf(2))
    try:
        PartialEnsemble(schema, ((1, root),), missing=frozenset({(0, 9)}))
    except ValueError:
        pass
    else:
        raise AssertionError('unknown leaf id must be rejected')
    try:
        ArchiveRecord('', 1, (1,), 1)
    except ValueError:
        pass
    else:
        raise AssertionError('empty archive key must be rejected')
    try:
        ArchiveRecord('k', True, (1,), 1)
    except ValueError:
        pass
    else:
        raise AssertionError('boolean version must not count as an integer')


def test_missing_value_routing_uses_declared_branch():
    schema = Schema(('x',))
    root = Split(0, 0, Leaf(1), Leaf(2), missing_left=False)
    model = PartialEnsemble(schema, ((1, root),), missing=frozenset({(0, 1)}))
    vector_none, hits_none = model.row_vector((None,))
    vector_right, hits_right = model.row_vector((1,))
    assert vector_none == vector_right and hits_none and hits_right


if __name__ == '__main__':
    tests = [value for name, value in sorted(globals().items())
             if name.startswith('test_') and callable(value)]
    for test in tests:
        test()
        print(f'ok {test.__name__}')
    print(f'{len(tests)} edge checks passed')
