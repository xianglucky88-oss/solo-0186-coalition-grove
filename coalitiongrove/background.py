"""Own weighted backgrounds, stable row identity and feature compatibility."""
from dataclasses import dataclass
from .values import number
from .weights import normalize


@dataclass(frozen=True)
class ReferenceRow:
    key: str
    values: tuple
    weight: object = 1
    cohort: str = ''


@dataclass(frozen=True)
class Background:
    schema: object
    rows: tuple

    def __post_init__(self):
        rows = tuple(ReferenceRow(r.key, self.schema.normalize(r.values), number(r.weight), r.cohort)
                     for r in self.rows)
        if any(not isinstance(r.key, str) or not r.key for r in rows) or len({r.key for r in rows}) != len(rows):
            raise ValueError('background requires distinct nonempty row keys')
        normalize(r.weight for r in rows)
        object.__setattr__(self, 'rows', rows)
