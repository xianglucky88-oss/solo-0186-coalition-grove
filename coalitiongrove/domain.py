"""Finite declared request domains, explicit missing values and purchasable groups."""
from dataclasses import dataclass
from itertools import product
from .values import number


class _Unknown:
    """Marker for a feature that has not been obtained yet."""

    __slots__ = ()

    def __repr__(self):
        return 'UNKNOWN'

    def __bool__(self):
        return False

    def __eq__(self, other):
        return isinstance(other, _Unknown)

    def __hash__(self):
        return 0x5EED


UNKNOWN = _Unknown()


def _value(value):
    return None if value is None else number(value)


def _key(row):
    return tuple((0,) if value is None else (1, value) for value in row)


@dataclass(frozen=True)
class FeatureGroup:
    """A named group bought as a unit, including any already-known overlap."""

    name: str
    features: tuple
    fee: object

    def __post_init__(self):
        name = self.name
        if not isinstance(name, str) or not name:
            raise ValueError('group name must be a nonempty string')
        features = tuple(self.features)
        if not features or any(not isinstance(f, str) or not f for f in features):
            raise ValueError('group features must be nonempty names')
        if len(set(features)) != len(features):
            raise ValueError('duplicate feature in group')
        fee = number(self.fee)
        if fee < 0:
            raise ValueError('group fee must be nonnegative')
        object.__setattr__(self, 'features', features)
        object.__setattr__(self, 'fee', fee)


@dataclass(frozen=True)
class DeclaredDomain:
    """The finite set of legal complete feature rows.

    ``None`` is a declared missing value and therefore known at request time.
    Every other value in a row is the truth that a group purchase may reveal.
    """

    names: tuple
    rows: tuple

    def __post_init__(self):
        names = tuple(self.names)
        if not 1 <= len(names) <= 14 or any(not isinstance(n, str) or not n for n in names):
            raise ValueError('one to fourteen feature names required')
        if len(set(names)) != len(names):
            raise ValueError('duplicate feature name')
        rows = tuple(tuple(_value(v) for v in row) for row in self.rows)
        if not rows:
            raise ValueError('declared domain must contain at least one legal row')
        if any(len(row) != len(names) for row in rows):
            raise ValueError('domain row width mismatch')
        if len(set(rows)) != len(rows):
            raise ValueError('duplicate legal row')
        rows = tuple(sorted(rows, key=_key))
        object.__setattr__(self, 'names', names)
        object.__setattr__(self, 'rows', rows)

    @classmethod
    def from_values(cls, names, values, *, forbidden=()):
        """Enumerate a product domain minus partial assignments that may not co-occur."""
        names = tuple(names)
        values = {name: tuple(_value(v) for v in choices) for name, choices in values.items()}
        if set(values) != set(names):
            raise ValueError('every feature needs an explicit finite value set')
        if any(len(set(choices)) != len(choices) for choices in values.values()):
            raise ValueError('duplicate value in a feature domain')
        constraints = []
        for constraint in forbidden:
            pairs = tuple((name, _value(value)) for name, value in constraint)
            if not pairs or len({name for name, _ in pairs}) != len(pairs):
                raise ValueError('a forbidden constraint needs distinct features')
            if any(name not in names for name, _ in pairs):
                raise ValueError('forbidden constraint names an unknown feature')
            constraints.append(pairs)
        legal = []
        for row in product(*(values[name] for name in names)):
            row = tuple(row)
            if all(not all(row[names.index(name)] == value for name, value in pairs)
                   for pairs in constraints):
                legal.append(row)
        if not legal:
            raise ValueError('declared domain is empty')
        return cls(names, tuple(legal))

    def index(self, name):
        try:
            return self.names.index(name)
        except ValueError:
            raise ValueError(f'unknown feature {name!r}') from None

    def null_mask(self, row):
        return sum(1 << i for i, value in enumerate(row) if value is None)

    def declared_masks(self):
        return tuple(sorted({self.null_mask(row) for row in self.rows}))

    def rows_for_mask(self, mask):
        """Rows whose explicitly declared missing pattern is exactly ``mask``."""
        return tuple(row for row in self.rows if self.null_mask(row) == mask)

    def consistent(self, known, mask=None):
        """Legal rows agreeing with the known entries; optionally restricted to a seed."""
        if len(known) != len(self.names):
            raise ValueError('known assignment width mismatch')
        candidates = self.rows if mask is None else self.rows_for_mask(mask)
        return tuple(row for row in candidates
                     if all(value is UNKNOWN or value == row[i] for i, value in enumerate(known)))

    def legal(self, row):
        return tuple(_value(v) for v in row) in self.rows
