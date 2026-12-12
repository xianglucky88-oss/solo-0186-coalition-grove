"""End-to-end deployed purchase policy: a certified plan for one declared domain.

Run ``python3 -m coalitiongrove.purchase_demo``. The demo certifies a policy
over a whole declared domain, drives requests through the online lifecycle,
proves re-sharding invariance, and audits the service's charge record.
"""
from .background import ReferenceRow
from .domain import DeclaredDomain, FeatureGroup, UNKNOWN
from .ensemble import Ensemble
from .purchase import Batch, Charge, audit
from .schema import Schema
from .strategy import NotDeployable, repartition_check, plan
from .tree import Leaf, Split


SCHEMA = Schema(('segment', 'tier', 'region'))
DOMAIN = DeclaredDomain.from_values(SCHEMA.names, {
    'segment': (0, 1),
    'tier': (0, 1, None),
    'region': (0, 1, 2),
}, forbidden=((('segment', 0), ('tier', None), ('region', 2)),))
GROUPS = (FeatureGroup('profile', ('segment', 'tier'), 2),
          FeatureGroup('geo', ('region',), 3))
MODEL = Ensemble(SCHEMA, (
    (1, Split(0, 0, Leaf(-1), Split(1, 0, Leaf(2), Leaf(4))),),
    (1, Split(2, 1, Leaf(0), Leaf(6))),
), offset=0)
REFERENCE = (
    ReferenceRow('ref-north', (1, 1, 0), 1),
    ReferenceRow('ref-south', (0, 1, 2), 3),
    ReferenceRow('ref-missing', (1, None, 1), 2),
    ReferenceRow('ref-never', (1, 0, 2), 0),
)
THRESHOLD = 3
QUOTA = 5


def certified():
    result = plan(MODEL, DOMAIN, GROUPS, REFERENCE, threshold=THRESHOLD, quota=QUOTA)
    if not result.deployable:
        raise NotDeployable(result.reason)
    return result


def drive():
    plan_result = certified()
    batch = Batch(plan_result.policy)
    batch.accept('alpha', (UNKNOWN, None, UNKNOWN))
    while True:
        done, label = batch.decide('alpha')
        if done:
            return plan_result, batch, label
        application = batch.apply_for('alpha', label)
        group = plan_result.policy.feature_offsets[label]
        truth = (1, None, 1)
        batch.report('alpha', application, tuple(truth[offset] for offset in group))


def main():
    plan_result, batch, label = drive()
    check = repartition_check(MODEL, DOMAIN, GROUPS, REFERENCE,
                              (('east', REFERENCE[:2]), ('west', REFERENCE[2:])),
                              threshold=THRESHOLD, quota=QUOTA)
    if not check['deployable'] or check['expected_cost'] != plan_result.expected_cost:
        raise AssertionError('repartitioning changed the optimal fee or deployability')
    charges = [Charge(receipt.request, receipt.application, receipt.fee)
               for receipt in batch.receipts()]
    report = audit(batch.receipts(), charges)
    print({
        'label': label,
        'fee': batch.state('alpha').fee,
        'required_groups': batch.state('alpha').completed,
        'optimal_reference_average': plan_result.expected_cost,
        'domain_fee_ceiling': plan_result.domain_max_cost,
        'audit_clean': report.clean(),
    })


if __name__ == '__main__':
    main()
