"""Portable conditional prediction reports with no background rows on the wire."""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Estimate:
    key: str
    prediction: Fraction
    values: tuple
    support: tuple


@dataclass(frozen=True)
class ShardReport:
    batch: str
    shard: str
    features: tuple
    weight: Fraction
    estimates: tuple

    def as_record(self):
        return {
            'batch': self.batch,
            'shard': self.shard,
            'features': self.features,
            'weight': str(self.weight),
            'estimates': [
                {'key': row.key, 'prediction': str(row.prediction),
                 'values': [None if value is None else str(value) for value in row.values],
                 'support': [str(value) for value in row.support]}
                for row in self.estimates
            ],
        }

    @classmethod
    def from_record(cls, record):
        def exact(value):
            if not isinstance(value, str):
                raise ValueError('expected an exact rational string')
            return Fraction(value)

        estimates = tuple(Estimate(row['key'], exact(row['prediction']),
                                   tuple(None if x is None else exact(x) for x in row['values']),
                                   tuple(exact(x) for x in row['support']))
                          for row in record['estimates'])
        return cls(record['batch'], record['shard'], tuple(record['features']),
                   exact(record['weight']), estimates)
