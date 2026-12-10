"""Collect exactly one reply from each member of a fixed dispatch."""
from dataclasses import dataclass


def _keys(sequence):
    result = tuple(sequence)
    if any(not isinstance(key, str) or not key for key in result) or len(set(result)) != len(result):
        raise ValueError('dispatch keys must be distinct nonempty strings')
    return result


@dataclass(frozen=True)
class Dispatch:
    batch: str
    shards: tuple
    features: tuple
    queries: tuple

    def __post_init__(self):
        if not isinstance(self.batch, str) or not self.batch:
            raise ValueError('batch key is required')
        for name in ('shards', 'features', 'queries'):
            object.__setattr__(self, name, _keys(getattr(self, name)))
        if not self.shards or not 1 <= len(self.features) <= 14:
            raise ValueError('expected shards and a supported feature schema')


def collect(dispatch, reports):
    expected = set(dispatch.shards)
    received = {}
    for report in reports:
        if report.batch != dispatch.batch or report.shard not in expected:
            raise ValueError('report does not belong to this dispatch')
        if report.shard in received:
            raise ValueError(f'duplicate reply for {report.shard}')
        if report.features != dispatch.features:
            raise ValueError(f'feature order mismatch for {report.shard}')
        if tuple(row.key for row in report.estimates) != dispatch.queries:
            raise ValueError(f'query order mismatch for {report.shard}')
        received[report.shard] = report
    if received.keys() != expected:
        raise ValueError('dispatch has missing replies')
    return tuple(received[shard] for shard in dispatch.shards)
