"""Portable permit-accounted conditional reports with no rows on the wire."""
from dataclasses import dataclass
from fractions import Fraction


def permit_id(station, epoch, serial):
    """One scoring permit, attributed to exactly one station and epoch."""
    if not isinstance(station, str) or not station:
        raise ValueError('station key is required')
    if type(epoch) is not int or epoch < 0:
        raise ValueError('epoch must be a nonnegative integer')
    if type(serial) is not int or serial < 1:
        raise ValueError('permit serials are positive integers')
    return f'{station}@{epoch}#{serial}'


def parse_permit(permit):
    """Recover the (station, epoch, serial) attribution of a permit id."""
    if not isinstance(permit, str):
        raise ValueError('permit id must be a string')
    station, at, rest = permit.rpartition('@')
    epoch, hash_, serial = rest.partition('#')
    if not at or not hash_ or not station:
        raise ValueError(f'malformed permit id: {permit!r}')
    try:
        epoch, serial = int(epoch), int(serial)
    except ValueError:
        raise ValueError(f'malformed permit id: {permit!r}') from None
    if epoch < 0 or serial < 1:
        raise ValueError(f'malformed permit id: {permit!r}')
    return station, epoch, serial


@dataclass(frozen=True)
class MassEstimate:
    """One real query's raw cohort masses; the prediction only from its responsible station."""
    key: str
    prediction: object
    support_mass: tuple
    score_mass: tuple


@dataclass(frozen=True)
class PermitReport:
    batch: str
    station: str
    epoch: int
    features: tuple
    weight: object
    permits: tuple
    estimates: tuple

    def as_record(self):
        return {
            'batch': self.batch,
            'station': self.station,
            'epoch': self.epoch,
            'features': self.features,
            'weight': str(self.weight),
            'permits': list(self.permits),
            'estimates': [
                {'key': row.key,
                 'prediction': None if row.prediction is None else str(row.prediction),
                 'support_mass': [str(mass) for mass in row.support_mass],
                 'score_mass': [str(mass) for mass in row.score_mass]}
                for row in self.estimates
            ],
        }

    @classmethod
    def from_record(cls, record):
        def exact(value):
            if not isinstance(value, str):
                raise ValueError('expected an exact rational string')
            return Fraction(value)

        if type(record['epoch']) is not int or record['epoch'] < 0:
            raise ValueError('epoch must be a nonnegative integer')
        estimates = tuple(MassEstimate(row['key'],
                                       None if row['prediction'] is None else exact(row['prediction']),
                                       tuple(exact(mass) for mass in row['support_mass']),
                                       tuple(exact(mass) for mass in row['score_mass']))
                          for row in record['estimates'])
        permits = tuple(record['permits'])
        if any(not isinstance(permit, str) for permit in permits):
            raise ValueError('permit ids must be strings')
        return cls(record['batch'], record['station'], record['epoch'], tuple(record['features']),
                   exact(record['weight']), permits, estimates)
