"""Offline acceptance checks for archived leaf-score recovery."""
import sys
from fractions import Fraction
from itertools import combinations

sys.path.insert(0, '/workspace')

from coalitiongrove.schema import Schema
from coalitiongrove.tree import Leaf, Split
from coalitiongrove.leaf_recovery import (
    ArchiveRecord, ArchiveResolution, BatchPlan, EditionConflict,
    Inference, PartialEnsemble, TestBatch, ValidationRow,
    build_edition, infer, infer_batch, merge_archives,
    partitioned_edition, plan_batches, resolve_archive)
from coalitiongrove.rational_system import RationalSystem


def build_model(missing=None, offset=0):
    schema = Schema(('x', 'y'))
    # Tree 0: leaf 0 = 1 (x<=0), leaf 1 = 7
    t0 = Split(0, 0, Leaf(Fraction(1)), Leaf(Fraction(7)))
    # Tree 1 with explicit missing routing: leaf 2 = -2, leaf 3 = 3
    t1 = Split(1, 0, Leaf(Fraction(-2)), Leaf(Fraction(3)), missing_left=False)
    return PartialEnsemble(
        schema, ((Fraction(2), t0), (Fraction(1), t1)),
        missing=frozenset(missing or ()), offset=Fraction(offset))


def test_rref_and_free_variables():
    # x0 + x1 = 5 ; x0 = 2  => x1 = 3; unknown x2 stays free.
    system = RationalSystem.build(3, (((1, 1, 0), 5), ((1, 0, 0), 2)))
    assert not system.contradictory and system.rank == 2
    assert system.value((0, 1, 0)) == 3
    assert system.value((0, 0, 1)) is None
    assert system.value((1, 1, 1)) is None
    bad = system.with_equations((((1, 0, 0), 9),))
    assert bad.contradictory and bad.value((0, 1, 0)) is None
    zero = RationalSystem.build(2, ((((0, 0), 1),)))
    assert zero.contradictory


def test_archive_version_arbitration():
    r1 = ArchiveRecord('k', 1, (1, 1), 4)
    r2_same = ArchiveRecord('k', 2, (1, 1), 4)
    r2_other = ArchiveRecord('k', 2, (0, 0), 5)
    resolution = resolve_archive([r1, r2_same])
    assert resolution.ok and len(resolution.active) == 1
    try:
        resolve_archive([r1, r2_same, r2_other])
    except EditionConflict as exc:
        assert exc.conflicts[0][0] == 'k'
    else:
        raise AssertionError('conflicting highest versions must fail')

    # A different payload at a strictly lower version is not a conflict:
    # only highest-version contents arbitrate the key.
    stale = resolve_archive([
        ArchiveRecord('k', 1, (0, 0), 99),
        ArchiveRecord('k', 2, (1, 1), 4),
        ArchiveRecord('k', 2, (1, 1), 4)])
    assert stale.ok and stale.active[0].total == 4

    # A withdrawal at a higher version removes the constraint entirely.
    withdrawn = resolve_archive([r1, ArchiveRecord('k', 3, withdrawn=True)])
    assert withdrawn.ok and not withdrawn.active and withdrawn.withdrawn_keys == {'k'}

    # Older versions cannot override a withdrawal or a newer payload.
    resolution = resolve_archive([r2_same, r1, ArchiveRecord('k', 3, withdrawn=True)])
    assert not resolution.active
    try:
        resolve_archive([r2_same, r2_other, r1])
    except EditionConflict:
        pass
    else:
        raise AssertionError('older re-report cannot repair a conflict')


def test_inference_direct_confirmed_pending_and_repair():
    model = build_model(missing=((0, 1), (1, 1)), offset=Fraction(1, 2))
    low = (0, 0)    # retained leaves 0,2
    high = (1, 1)   # missing leaves 1,3
    # 2*1 + (-2) + 1/2
    assert model.direct_score(low) == Fraction(1, 2)
    # One equation pins the weighted sum 2*L1 + L3 but not each leaf.
    records = [ArchiveRecord('h', 1, high, Fraction(35, 2))]  # 2*7+3+1/2
    edition = build_edition(model, records)
    direct = infer(edition, low)
    confirmed = infer(edition, high)
    assert direct.status == 'direct' and direct.score == Fraction(1, 2)
    assert confirmed.status == 'confirmed' and confirmed.score == Fraction(35, 2)
    # A row that routes to one missing leaf alone is not determined.
    only_one = (1, 0)
    pending = infer(edition, only_one)
    assert pending.status == 'pending' and pending.score is None

    # Contradictory archived total parks the whole edition for repair,
    # while fully retained rows remain directly serviceable.
    broken = build_edition(model, records + [
        ArchiveRecord('h2', 1, high, Fraction(1)),
        ArchiveRecord('h2', 2, high, Fraction(1)),
    ])
    assert broken.repair_required
    assert infer(broken, low).status == 'direct'
    assert infer(broken, high).status == 'pending'
    assert infer(broken, only_one).status == 'pending'


def test_withdrawal_returns_score_to_pending():
    model = build_model(missing=((0, 1), (1, 1)))
    high = (1, 1)
    before = build_edition(model, [ArchiveRecord('h', 1, high, 17)])
    assert infer(before, high).status == 'confirmed'
    after = build_edition(model, [
        ArchiveRecord('h', 1, high, 17),
        ArchiveRecord('h', 2, withdrawn=True)])
    assert infer(after, high).status == 'pending'


def test_minimum_batch_selection_and_tie_break():
    model = build_model(missing=((0, 1), (1, 1)))
    high = (1, 1)
    only_t0_missing = (1, 0)   # weight 2 on leaf 1, retained leaf 2
    only_t1_missing = (0, 1)   # retained leaf 0, missing leaf 3
    validation = [ValidationRow(high), ValidationRow(only_t0_missing),
                  ValidationRow(only_t1_missing, declared_missing=True)]

    # No archive evidence initially: nothing hitting a gap is determined.
    edition = build_edition(model, [])
    batches = [
        TestBatch('B-first', [high]),
        TestBatch('A-second', [only_t0_missing, only_t1_missing]),
        TestBatch('C-third', [only_t1_missing]),
    ]
    plan = plan_batches(edition, batches, validation)
    assert plan.feasible and plan.billing_count == 1
    # The single batch covering both distinct missing coordinates wins,
    # even though B-first appears earlier in the list.
    assert plan.batch_ids == ('A-second',)
    assert all(report.determined for report in plan.validation)
    assert plan.validation[2].declared_missing

    # Tie between one-batch options resolves on the batch-id sequence.
    tied = plan_batches(edition, [
        TestBatch('Z', [high, only_t0_missing, only_t1_missing]),
        TestBatch('A', [high, only_t0_missing, only_t1_missing])], validation)
    assert tied.batch_ids == ('A',)

    # Two-batch ties compare full id sequences lexicographically among the
    # feasible pairs; two single-direction batches are required to span both.
    catalog = [
        TestBatch('B', [only_t0_missing]),
        TestBatch('A', [only_t1_missing]),
        TestBatch('C', [only_t0_missing]),
        TestBatch('A2', [only_t1_missing])]
    two_way = plan_batches(edition, catalog, validation)
    feasible_pairs = []
    for pair in combinations(range(len(catalog)), 2):
        system = edition.system.with_vectors(
            [model.row_vector(row)[0]
             for index in pair for row in catalog[index].rows])
        if all(system.in_span(model.row_vector(item.values if hasattr(item, 'values') else item)[0])
               for item in validation):
            feasible_pairs.append(tuple(catalog[i].batch_id for i in pair))
    assert two_way.batch_ids == min(feasible_pairs) == ('A', 'C')
    assert two_way.billing_count == 2

    # With an insufficient catalog, the caller is told which identities stay open.
    insufficient = plan_batches(edition, [TestBatch('only-h', [high])], validation)
    assert not insufficient.feasible and insufficient.batch_ids == ()
    pending = set(insufficient.pending_identities)
    assert model.identity(only_t0_missing) in pending
    assert model.identity(only_t1_missing) in pending

    # A genuinely two-batch cover needs three independent missing directions.
    schema3 = Schema(('x', 'y', 'z'))
    u0 = Split(0, 0, Leaf(0), Leaf(1))
    u1 = Split(1, 0, Leaf(0), Leaf(1))
    u2 = Split(2, 0, Leaf(0), Leaf(1))
    model3 = PartialEnsemble(
        schema3, ((1, u0), (1, u1), (1, u2)),
        missing=frozenset({(0, 1), (1, 1), (2, 1)}))
    r01 = (1, 1, 0)   # missing leaves 0,1
    r02 = (1, 0, 1)   # missing leaves 0,2
    r12 = (0, 1, 1)   # missing leaves 1,2
    targets3 = [ValidationRow(r01), ValidationRow(r02), ValidationRow(r12)]
    edition3 = build_edition(model3, [])
    # D1 spans directions {01,02}; D2 repeats 01 and adds the last direction 12.
    two_batch = plan_batches(edition3, [
        TestBatch('D1', [r01, r02]),
        TestBatch('D2', [r01, r12])], targets3)
    assert two_batch.feasible and two_batch.batch_ids == ('D1', 'D2')
    assert two_batch.billing_count == 2
    assert not plan_batches(edition3, [TestBatch('D1', [r01, r02])],
                            targets3).feasible
    assert not plan_batches(edition3, [TestBatch('D2', [r01, r12])],
                            targets3).feasible


def test_archive_evidence_reduces_batches():
    model = build_model(missing=((0, 1), (1, 1)))
    high = (1, 1)
    only_t1_missing = (0, 1)
    validation = [ValidationRow(high), ValidationRow(only_t1_missing)]
    edition = build_edition(model, [ArchiveRecord('h', 1, high, 17)])
    # high is confirmed from the archive; only one batch coordinate remains.
    plan = plan_batches(edition, [TestBatch('B', [only_t1_missing])], validation)
    assert plan.feasible and plan.batch_ids == ('B',)
    empty = plan_batches(edition, [], [ValidationRow(high)])
    assert empty.feasible and empty.batch_ids == () and empty.billing_count == 0


def test_repartition_matches_centralized_archive():
    model = build_model(missing=((0, 1), (1, 1)), offset=Fraction(3))
    records = [
        ArchiveRecord('k', 1, (1, 1), 20),
        ArchiveRecord('k', 2, (1, 1), 20),
        ArchiveRecord('j', 1, (1, 0), 12),
        ArchiveRecord('w', 1, (0, 1), -1),
        ArchiveRecord('w', 2, withdrawn=True),
    ]
    central = build_edition(model, records)
    shard_a = records[:2]
    shard_b = records[2:4]
    shard_c = records[4:]
    # Try every permutation of arrival order and a different row grouping.
    import itertools
    for order in itertools.permutations((shard_a, shard_b, shard_c)):
        rebuilt = partitioned_edition(model, *order)
        assert rebuilt.system.rows == central.system.rows
        assert rebuilt.system.contradictory == central.system.contradictory
        assert rebuilt.resolution.latest_versions == central.resolution.latest_versions
    regrouped = partitioned_edition(model, [records[0], records[2], records[4]],
                                    [records[1], records[3]])
    assert regrouped.system.rows == central.system.rows

    rows = [(1, 1), (1, 0), (0, 1), (0, 0)]
    first = infer_batch(central, rows)
    second = infer_batch(regrouped, list(reversed(rows)))
    assert [r.identity for r in first] == [r.identity for r in reversed(second)]
    assert [r.status for r in first] == [r.status for r in reversed(second)]
    assert [r.score for r in first] == [r.score for r in reversed(second)]


def test_sample_identity_is_order_independent():
    model = build_model(missing=((0, 1),))
    a = infer_batch(build_edition(model, []), [(1, 1), (1, 1)])
    assert a[0].identity == a[1].identity and a[0].status == a[1].status
    plan = plan_batches(build_edition(model, []),
                        [TestBatch('B', [(1, 1)])],
                        [ValidationRow((1, 1)), ValidationRow((1, 1))])
    assert plan.feasible and plan.batch_ids == ('B',)


if __name__ == '__main__':
    tests = [value for name, value in sorted(globals().items())
             if name.startswith('test_') and callable(value)]
    for test in tests:
        test()
        print(f'ok {test.__name__}')
    print(f'{len(tests)} checks passed')
