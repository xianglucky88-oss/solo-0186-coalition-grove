"""Fixed-point device contract and canonical wire encoding.

A device publishes the exact arithmetic envelope a compressed ensemble must
run inside: a public starting accumulator value, the finite ordered grid of
legal leaf contributions, and the inclusive clipping range applied after every
tree. Every value is rational, so a reference simulator and the fixed-point
device agree without implicit rounding.
"""
from dataclasses import dataclass
import hashlib
import json
from fractions import Fraction

from .values import number


def rational(value):
    """Normalize an exact rational and reject anything floating-point fuzzy."""
    return number(value)


def canonical_json(obj):
    """Stable JSON text used for all digests and cross-station compatibility."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def digest(obj):
    """SHA-256 digest over the canonical JSON encoding of an object."""
    return hashlib.sha256(canonical_json(obj).encode('utf-8')).hexdigest()


@dataclass(frozen=True)
class DeviceConvention:
    """Public arithmetic envelope shared by every station before calibration."""

    start: Fraction
    leaf_grid: tuple
    lower: Fraction
    upper: Fraction

    def __post_init__(self):
        object.__setattr__(self, 'start', rational(self.start))
        grid = tuple(rational(value) for value in self.leaf_grid)
        if not grid:
            raise ValueError('the leaf grid must be nonempty')
        if any(grid[i] >= grid[i + 1] for i in range(len(grid) - 1)):
            raise ValueError('the leaf grid must be strictly ordered')
        lower, upper = rational(self.lower), rational(self.upper)
        if lower > upper:
            raise ValueError('clipping range is inverted')
        if not lower <= self.start <= upper:
            raise ValueError('the public start must lie inside the clipping range')
        if any(not lower <= value <= upper for value in grid):
            raise ValueError('every leaf grid value must lie inside the clipping range')
        object.__setattr__(self, 'leaf_grid', grid)
        object.__setattr__(self, 'lower', lower)
        object.__setattr__(self, 'upper', upper)

    def clip(self, value):
        if value < self.lower:
            return self.lower
        if value > self.upper:
            return self.upper
        return value

    def as_record(self):
        return {
            'start': str(self.start),
            'leaf_grid': [str(value) for value in self.leaf_grid],
            'lower': str(self.lower),
            'upper': str(self.upper),
        }

    @classmethod
    def from_record(cls, record):
        exact = lambda key: Fraction(record[key])
        return cls(exact('start'), tuple(Fraction(value) for value in record['leaf_grid']),
                   exact('lower'), exact('upper'))

    @property
    def digest(self):
        return digest(self.as_record())
