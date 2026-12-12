"""Exact checks for the whole-domain group-purchase policy."""
import unittest
from fractions import Fraction

from coalitiongrove.background import ReferenceRow
from coalitiongrove.domain import UNKNOWN, DeclaredDomain, FeatureGroup
from coalitiongrove.ensemble import Ensemble
from coalitiongrove.purchase import Batch, Charge, FrozenRequest, audit, settle
from coalitiongrove.schema import Schema
from coalitiongrove.strategy import NotDeployable, optimal_cost, plan, repartition_check
from coalitiongrove.tree import Leaf, Split


SCHEMA = Schema(('a', 'b', 'c'))
DOMAIN = DeclaredDomain.from_values(SCHEMA.names, {
    'a': (0, 1), 'b': (0, 1, None), 'c': (0, 1),
})
GROUPS = (FeatureGroup('profile', ('a', 'b'), 2), FeatureGroup('geo', ('c',), 1))
MODEL = Ensemble(SCHEMA, ((1, Split(2, 0, Leaf(-9),
                                     Split(0, 0, Leaf(2),
                                           Split(1, 0, Leaf(-8), Leaf(4))))),))
REFERENCE = (ReferenceRow('r1', (1, 1, 0), 1),)
THRESHOLD = 0
QUOTA = 3
REFERENCE_MASS = {DOMAIN.rows.index(REFERENCE[0].values): REFERENCE[0].weight}


def certified():
    return plan(MODEL, DOMAIN, GROUPS, REFERENCE, threshold=THRESHOLD, quota=QUOTA)


class StrategyTest(unittest.TestCase):
    def test_whole_domain_matches_original_labels(self):
        result = certified()
        self.assertTrue(result.deployable)
        for index, label, fee, purchased in result.domain_costs:
            truth = MODEL.predict_normalized(DOMAIN.rows[index]) >= THRESHOLD
            self.assertEqual(label, truth)
            self.assertLessEqual(fee, QUOTA)

    def test_reference_average_is_exact_and_weighted(self):
        result = certified()
        self.assertEqual(result.expected_cost, Fraction(1, 1))
        self.assertEqual(result.total_weight, Fraction(1, 1))
        self.assertEqual(result.domain_max_cost, Fraction(3, 1))

    def test_absent_reference_combinations_are_still_covered(self):
        partial = plan(MODEL, DOMAIN, GROUPS, REFERENCE, threshold=THRESHOLD, quota=QUOTA)
        self.assertEqual(len(partial.domain_costs), len(DOMAIN.rows))

    def test_uncovered_feature_reports_undeployable(self):
        only_profile = [FeatureGroup('profile', ('a', 'b'), 2)]
        result = plan(MODEL, DOMAIN, only_profile, REFERENCE, threshold=THRESHOLD)
        self.assertFalse(result.deployable)
        with self.assertRaises(NotDeployable):
            optimal_cost(MODEL, DOMAIN, only_profile, REFERENCE, threshold=THRESHOLD)

    def test_shared_request_quota_can_make_the_domain_impossible(self):
        tight = plan(MODEL, DOMAIN, GROUPS, REFERENCE, threshold=THRESHOLD, quota=2)
        self.assertFalse(tight.deployable)
        wide = plan(MODEL, DOMAIN, GROUPS, REFERENCE, threshold=THRESHOLD, quota=3)
        self.assertTrue(wide.deployable)
        self.assertEqual(wide.domain_max_cost, 3)

    def test_declared_missing_is_known_without_purchase(self):
        schema = Schema(('x', 'y'))
        domain = DeclaredDomain(('x', 'y'), ((0, None), (1, None)))
        model = Ensemble(schema, ((1, Split(1, 0, Leaf(-1), Leaf(1))),))
        result = plan(model, domain, [FeatureGroup('x', ('x',), 9)],
                       (ReferenceRow('r', (0, None), 1),), threshold=0)
        self.assertTrue(result.deployable)
        self.assertEqual(result.expected_cost, 0)
        self.assertEqual(result.domain_max_cost, 0)

    def test_repartitioning_preserves_the_certificate(self):
        shards = (('east', (REFERENCE[0],)), ('west', ()))
        outcome = repartition_check(MODEL, DOMAIN, GROUPS, REFERENCE, shards,
                                    threshold=THRESHOLD, quota=QUOTA)
        self.assertTrue(outcome['deployable'])
        self.assertEqual(outcome['expected_cost'], Fraction(1, 1))
        self.assertEqual(outcome['domain_max_cost'], Fraction(3, 1))

    def test_repartitioning_rejects_a_changed_batch(self):
        shards = (('east', (ReferenceRow('other', (1, 1, 1), 1),)),)
        with self.assertRaises(ValueError):
            repartition_check(MODEL, DOMAIN, GROUPS, REFERENCE, shards, threshold=THRESHOLD)

    def test_reference_order_does_not_change_decisions(self):
        forward = plan(MODEL, DOMAIN, GROUPS, REFERENCE, threshold=THRESHOLD, quota=QUOTA)
        doubled = plan(MODEL, DOMAIN, GROUPS,
                       (ReferenceRow('r1', (1, 1, 0), 2),),
                       threshold=THRESHOLD, quota=QUOTA)
        self.assertEqual(forward.domain_costs, doubled.domain_costs)
        self.assertEqual(forward.expected_cost, doubled.expected_cost)


class PurchaseTest(unittest.TestCase):
    def setUp(self):
        policy = certified().policy
        self.policy = policy
        self.batch = Batch(policy)
        self.batch.accept('q1', (UNKNOWN, None, UNKNOWN))
        done, group = self.batch.decide('q1')
        self.assertFalse(done)
        self.first = self.batch.apply_for('q1', group)
        self.batch.complete(self.first, (0, None))
        state = self.batch.state('q1')
        self.assertEqual(state.known, (Fraction(0), None, UNKNOWN))
        done, group = self.batch.decide('q1')
        self.assertFalse(done)
        self.second = self.batch.apply_for('q1', group)
        self.batch.complete(self.second, (0,))
        done, label = self.batch.decide('q1')
        self.assertTrue(done)
        self.assertEqual(label, False)

    def test_online_fee_and_receipts_match_the_certificate(self):
        state = self.batch.state('q1')
        self.assertEqual(state.fee, Fraction(3, 1))
        self.assertEqual(len(self.batch.receipts()), 2)
        self.assertEqual(state.completed, (self.first.identity, self.second.identity))

    def test_resend_adds_no_cost_and_no_field(self):
        before = self.batch.state('q1').fee
        self.batch.complete(self.second, (0,))
        self.assertEqual(self.batch.state('q1').fee, before)
        self.assertEqual(len(self.batch.receipts()), 2)

    def test_conflicting_resend_freezes(self):
        with self.assertRaises(FrozenRequest):
            self.batch.complete(self.second, (1,))
        self.assertTrue(self.batch.state('q1').frozen)
        with self.assertRaises(FrozenRequest):
            self.batch.decide('q1')

    def test_a_contradiction_against_a_declared_missing_value_freezes(self):
        batch = Batch(self.policy)
        batch.accept('q2', (UNKNOWN, None, UNKNOWN))
        done, group = batch.decide('q2')
        application = batch.apply_for('q2', group)
        with self.assertRaises(FrozenRequest):
            batch.complete(application, (0, 1))
        self.assertTrue(batch.state('q2').frozen)
        self.assertEqual(batch.state('q2').fee, 0)
        self.assertEqual(batch.receipts(), ())

    def test_unrequested_report_never_advances(self):
        batch = Batch(self.policy)
        batch.accept('q3', (UNKNOWN, None, UNKNOWN))
        self.assertIsNone(batch.report('q3', 'never-issued#1', (0, None)))
        self.assertEqual(batch.state('q3').fee, 0)
        self.assertEqual(batch.receipts(), ())

    def test_audit_accepts_an_exact_record(self):
        receipts = self.batch.receipts()
        charges = [Charge(r.request, r.application, r.fee) for r in receipts]
        report = audit(receipts, charges)
        self.assertTrue(report.clean())
        self.assertEqual(len(report.matched), 2)

    def test_audit_separates_confirmed_from_incomplete(self):
        receipts = self.batch.receipts()
        charges = [Charge(r.request, r.application, r.fee) for r in receipts]
        charges[1] = Charge(charges[1].request, charges[1].application,
                            charges[1].amount + 1)
        over = audit(receipts, charges, complete=True)
        self.assertEqual([i.category for i in over.confirmed], ['duplicate_charge'])

        short = [Charge(receipts[0].request, receipts[0].application, 0),
                 Charge(receipts[1].request, receipts[1].application, receipts[1].fee)]
        final = audit(receipts, short, complete=True)
        self.assertEqual([i.category for i in final.confirmed], ['undercharge'])
        pending = audit(receipts, short, complete=False)
        self.assertEqual(pending.confirmed, ())
        self.assertEqual([i.category for i in pending.incomplete], ['undercharge'])

    def test_receiptless_charge_is_located_by_request_and_application(self):
        receipts = self.batch.receipts()
        charges = [Charge(r.request, r.application, r.fee) for r in receipts]
        charges.append(Charge('q1', 'q1#99', 1))
        report = audit(receipts, charges, complete=True)
        self.assertEqual([i.category for i in report.confirmed], ['charge_without_receipt'])
        self.assertEqual(report.confirmed[0].request, 'q1')
        self.assertEqual(report.confirmed[0].application, 'q1#99')
        with self.assertRaises(ValueError):
            settle(receipts, charges, complete=True)


class BruteForceOptimalityTest(unittest.TestCase):
    def test_exact_dp_matches_a_generic_search(self):
        def generic(purchased, candidates):
            labels = [MODEL.predict_normalized(DOMAIN.rows[i]) >= THRESHOLD
                      for i in candidates]
            if len(set(labels)) == 1:
                fee = sum(GROUPS[g].fee for g in range(len(GROUPS))
                          if purchased >> g & 1)
                return Fraction(0) if fee <= QUOTA else None
            best = None
            mass = sum((weight for i, weight in REFERENCE_MASS.items()
                        if i in candidates), Fraction(0))
            for group in range(len(GROUPS)):
                if purchased >> group & 1:
                    continue
                offsets = [DOMAIN.index(name) for name in GROUPS[group].features]
                parts = {}
                for i in candidates:
                    observation = tuple(DOMAIN.rows[i][o] for o in offsets)
                    parts.setdefault(observation, []).append(i)
                if len(parts) < 2:
                    continue
                cost, feasible = Fraction(0), True
                for part in parts.values():
                    value = generic(purchased | 1 << group, tuple(part))
                    if value is None:
                        feasible = False
                        break
                    cost += value
                if not feasible:
                    continue
                total = GROUPS[group].fee * mass + cost
                if best is None or total < best:
                    best = total
            return best

        expected = Fraction(0)
        for mask in DOMAIN.declared_masks():
            rows = tuple(i for i, row in enumerate(DOMAIN.rows)
                         if DOMAIN.null_mask(row) == mask)
            value = generic(0, rows)
            self.assertIsNotNone(value)
            expected += value
        self.assertEqual(expected, certified().expected_cost)


if __name__ == '__main__':
    unittest.main()
