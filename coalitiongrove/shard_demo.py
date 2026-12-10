"""Run the fixed-dispatch protocol with workers and reducer in separate processes."""
import argparse
import json
import sys
from fractions import Fraction

from .background import Background, ReferenceRow
from .ensemble import Ensemble
from .schema import Schema
from .shard_intake import Dispatch
from .shard_merge import pool
from .shard_report import ShardReport
from .shard_worker import score_shard
from .tree import Leaf, Split


SCHEMA = Schema(('signal', 'locale'))
QUERIES = (('alpha', (1, None)), ('beta', (1, 1)), ('twin', (1, None)), ('unseen', (1, -1)))
DISPATCH = Dispatch('baseline', ('east', 'west'), SCHEMA.names, tuple(key for key, _ in QUERIES))


def cohort(shard, *, skewed=False):
    # Different weights by locale give distinct conditional scores. Exposures
    # are balanced for the published queries unless this cohort has shifted.
    if shard not in DISPATCH.shards:
        raise ValueError('unknown example cohort')
    rows = {'east': ((1, None, 1), (1, 1, 1), (0, 1, 2), (-1, 0, 4)),
            'west': ((1, None, 2), (1, 1, 2), (-1, 1, 4), (0, 0, 8))}[shard]
    if skewed and shard == 'west':
        rows = (*rows[:-1], (0, 0, 2))
    return Background(SCHEMA, tuple(ReferenceRow(f'{shard}-{index}', (signal, locale), weight)
                                    for index, (signal, locale, weight) in enumerate(rows)))


def model():
    return Ensemble(SCHEMA, ((Fraction(2, 3), Split(0, -1, Leaf(-3), Leaf(5))),
                            (1, Split(1, 0, Leaf(2), Leaf(11), missing_left=True))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest='command', required=True)
    work = mode.add_parser('work')
    work.add_argument('shard', choices=DISPATCH.shards)
    work.add_argument('--skewed', action='store_true')
    mode.add_parser('pool')
    args = parser.parse_args()
    try:
        if args.command == 'work':
            record = score_shard(DISPATCH.batch, args.shard, model(), QUERIES,
                                 cohort(args.shard, skewed=args.skewed)).as_record()
        else:
            result = pool(DISPATCH, (ShardReport.from_record(json.loads(line)) for line in sys.stdin))
            record = ShardReport(result.batch, 'pooled', DISPATCH.features,
                                 result.total_weight, result.estimates).as_record()
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
