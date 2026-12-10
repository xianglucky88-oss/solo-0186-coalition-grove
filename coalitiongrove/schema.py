"""Bound exact coalition width and validate complete model input rows."""
from dataclasses import dataclass
from .values import row


@dataclass(frozen=True)
class Schema:
    names: tuple

    def __post_init__(self):
        names = tuple(self.names)
        if not 1 <= len(names) <= 14 or any(not isinstance(x, str) or not x for x in names):
            raise ValueError('one to fourteen named features required')
        if len(set(names)) != len(names):
            raise ValueError('duplicate feature name')
        object.__setattr__(self, 'names', names)

    def normalize(self, vector):
        vector = row(vector)
        if len(vector) != len(self.names):
            raise ValueError('feature width mismatch')
        return vector
