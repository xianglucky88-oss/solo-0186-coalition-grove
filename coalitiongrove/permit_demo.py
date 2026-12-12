"""Run the permit-scheduled dispatch protocol with separated fault reporting."""
import argparse
from dataclasses import replace
from fractions import Fraction
import json
import random
import sys

from .background import Background, ReferenceRow
from .batch_reference import conditional_batch_reference
from .ensemble import Ensemble
from .permit_merge import DispatchFault, pool_scheduled
from .permit_plan import GroupOptions, InfeasibleDispatch, StationOffer, plan_dispatch, schedule
from .permit_report import MassEstimate, PermitReport, permit_id
from .permit_worker import score_scheduled
from .schema import Schema
from .shard_intake import Dispatch
from .shard_merge import pool
from .shard_worker import score_shard
from .tree import Leaf, Split


SCHEMA = Schema(('signal', 'locale'))
QUERIES = (('alpha', (1, None)), ('beta', (1, 1)), ('twin', (1, None)),
           ('delta', (0, 1)), ('echo', (-1, 0)), ('extra', (7, 7)))
SLOTS = ('pad-north', 'alpha', 'beta', 'pad-south', 'twin', 'delta', 'echo', 'extra')
GROUPS = ('g-signal', 'g-pair', 'g-local', 'g-echo', 'g-extra')
QUERY_GROUP = ('g-signal', 'g-pair', 'g-signal', 'g-local', 'g-echo', 'g-extra')
EPOCHS = (4, 2, 9)
OFFERS = (StationOffer('east', 4, 2), StationOffer('west', 3, 2), StationOffer('south', 2, 2))
OPTIONS = (GroupOptions('g-signal', ('east', 'south'), ('east', 'south')),
           GroupOptions('g-pair', ('east', 'west'), ('west',)),
           GroupOptions('g-local', ('east', 'west'), ('east',)),
           GroupOptions('g-echo', ('west', 'south'), ('west',)),
           GroupOptions('g-extra', ('east', 'west'), ()))
DISPATCH = schedule('scheduled', SCHEMA.names, SLOTS, tuple(key for key, _ in QUERIES),
                    QUERY_GROUP, OFFERS, OPTIONS, EPOCHS)


def model():
    return Ensemble(SCHEMA, ((Fraction(2, 3), Split(0, -1, Leaf(-3), Leaf(5))),
                             (1, Split(1, 0, Leaf(2), Leaf(11), missing_left=True))))


def cohort(station):
    rows = {'east': (('e1', (1, None), 1), ('e2', (0, 1), 2)),
            'west': (('w1', (1, 1), 2), ('w2', (-1, 0), 4)),
            'south': (('s1', (1, None), 3), ('s2', (0, 0), 1))}[station]
    return Background(SCHEMA, tuple(ReferenceRow(key, vector, weight)
                                    for key, vector, weight in rows))


def serve(station, dispatch=DISPATCH):
    return score_scheduled(dispatch, station, model(), QUERIES, cohort(station))


def _brute_plan(offers, options):
    """Min-cost then lexicographically earliest assignment by exhaustive search."""
    stations = tuple(offer.station for offer in offers)
    order = {station: position for position, station in enumerate(stations)}
    slack = {offer.station: offer.quota - offer.reference_permits for offer in offers}
    if any(free < 0 for free in slack.values()):
        return None
    best = None

    def visit(group, used, cost, assignment):
        nonlocal best
        if group == len(options):
            key = (cost, tuple(order[station] for station in assignment))
            if best is None or key < best[0]:
                best = (key, assignment)
            return
        option = options[group]
        for station in sorted(option.candidates, key=order.get):
            if station in option.reusable:
                visit(group + 1, used, cost, assignment + (station,))
            elif used[station] < slack[station]:
                used[station] += 1
                visit(group + 1, used, cost + 1, assignment + (station,))
                used[station] -= 1

    visit(0, {station: 0 for station in stations}, 0, ())
    return None if best is None else best[1]


def _randomized_plans(trials=300):
    rng = random.Random(20261212)
    for _ in range(trials):
        stations = tuple(f's{i}' for i in range(rng.randint(1, 4)))
        offers = tuple(StationOffer(station, rng.randint(0, 4), rng.randint(0, 4))
                       for station in stations)
        options = []
        for group in range(rng.randint(1, 5)):
            candidates = tuple(station for station in stations if rng.random() < 0.7)
            reusable = tuple(station for station in candidates if rng.random() < 0.5)
            options.append(GroupOptions(f'g{group}', candidates, reusable))
        expected = _brute_plan(offers, options)
        try:
            actual = plan_dispatch(offers, options)
        except InfeasibleDispatch:
            actual = None
        if actual != expected:
            raise AssertionError(f'plan {actual} != brute-force optimum {expected}')


def _fault(reports, dispatch=DISPATCH):
    try:
        pool_scheduled(dispatch, reports)
    except DispatchFault as fault:
        return fault
    raise AssertionError('expected a dispatch fault')


def audit():
    if DISPATCH.assignment != ('east', 'west', 'east', 'west', 'east'):
        raise AssertionError('unexpected planned assignment')
    if DISPATCH.fillers != ('pad-north', 'pad-south'):
        raise AssertionError('filler slots changed')
    _randomized_plans()
    for offers in ((StationOffer('east', 4, 2), StationOffer('west', 3, 2), StationOffer('south', 1, 2)),
                   (StationOffer('east', 2, 2), StationOffer('west', 2, 2), StationOffer('south', 2, 2))):
        try:
            plan_dispatch(offers, OPTIONS)
        except InfeasibleDispatch:
            pass
        else:
            raise AssertionError('infeasible dispatch was not refused')
    legacy = Dispatch('legacy', DISPATCH.stations, SCHEMA.names, DISPATCH.queries)
    try:
        pool(legacy, [score_shard('legacy', station, model(), QUERIES, cohort(station))
                      for station in DISPATCH.stations])
    except ValueError:
        legacy_blocked = True
    else:
        raise AssertionError('unequal conditional exposure was pooled')
    reports = {station: serve(station) for station in DISPATCH.stations}
    wired = [PermitReport.from_record(json.loads(json.dumps(report.as_record())))
             for report in reports.values()]
    delivery = pool_scheduled(DISPATCH, wired)
    union = Background(SCHEMA, tuple(row for station in DISPATCH.stations
                                     for row in cohort(station).rows))
    reference = conditional_batch_reference(model(), QUERIES, union)
    for sample, estimate in zip(reference.samples, delivery.estimates, strict=True):
        support = tuple(mass / reference.total_weight for mass in sample.support_mass)
        if (estimate.key, estimate.prediction, estimate.values, estimate.support) != \
                (sample.key, sample.prediction, sample.values, support):
            raise AssertionError(f'pooled delivery disagrees with the centralized run for {sample.key}')
    if pool_scheduled(DISPATCH, [*wired, wired[0]]) != delivery:
        raise AssertionError('a duplicate report changed the delivery')
    reissued = replace(DISPATCH, epochs=(5, 2, 9))
    if _fault(wired, reissued).missing != ('east',):
        raise AssertionError('a stale epoch report was not voided')
    first = wired[0].estimates[0]
    tweaked = replace(first, score_mass=(first.score_mass[0] + 1, *first.score_mass[1:]))
    if _fault([*wired, replace(wired[0], estimates=(tweaked, *wired[0].estimates[1:]))]).conflicts != ('east',):
        raise AssertionError('conflicting receipts were not separated')
    if _fault([report for report in wired if report.station != 'south']).missing != ('south',):
        raise AssertionError('a missing report was not separated')
    over = replace(wired[2], permits=(*wired[2].permits, permit_id('south', 9, 3)))
    if _fault([*wired[:2], over]).over_quota != ('south',):
        raise AssertionError('an over-quota report was not separated')
    foreign = replace(wired[1], permits=(*wired[1].permits, permit_id('east', 4, 1)))
    if _fault([wired[0], foreign, wired[2]]).misattributed != ('west',):
        raise AssertionError('misattributed permits entered the delivery')
    padded = replace(wired[0], estimates=(*wired[0].estimates,
                                          MassEstimate('pad-north', 5, (1, 1, 1, 1), (2, 2, 2, 2))))
    if pool_scheduled(DISPATCH, [padded, *wired[1:]]) != delivery:
        raise AssertionError('filler slots entered scoring')
    return {
        'assignment': dict(zip(DISPATCH.groups, DISPATCH.assignment)),
        'permits_used': {station: len(report.permits) for station, report in reports.items()},
        'permit_total': sum(len(report.permits) for report in reports.values()),
        'delivered_weight': str(delivery.total_weight),
        'matches_centralized': True,
        'legacy_pooling_blocked': legacy_blocked,
        'faults_separated': ('conflicts', 'missing', 'over_quota', 'misattributed'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest='command', required=True)
    mode.add_parser('plan')
    work = mode.add_parser('work')
    work.add_argument('station', choices=DISPATCH.stations)
    mode.add_parser('pool')
    mode.add_parser('audit')
    args = parser.parse_args()
    try:
        if args.command == 'plan':
            record = {'batch': DISPATCH.batch,
                      'assignment': dict(zip(DISPATCH.groups, DISPATCH.assignment)),
                      'epochs': DISPATCH.station_epoch, 'quota': DISPATCH.station_quota,
                      'fillers': DISPATCH.fillers}
        elif args.command == 'work':
            record = serve(args.station).as_record()
        elif args.command == 'pool':
            result = pool_scheduled(DISPATCH, [PermitReport.from_record(json.loads(line))
                                               for line in sys.stdin])
            record = {'batch': result.batch, 'weight': str(result.total_weight),
                      'permits': {station: list(permits) for station, permits in result.permits},
                      'estimates': [
                          {'key': row.key, 'prediction': str(row.prediction),
                           'values': [None if value is None else str(value) for value in row.values],
                           'support': [str(value) for value in row.support]}
                          for row in result.estimates]}
        else:
            record = audit()
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
