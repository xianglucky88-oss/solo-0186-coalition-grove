"""Structured game results and a strict completeness boundary."""
from dataclasses import dataclass


class UnsupportedCoalition(ValueError):
    pass


@dataclass(frozen=True)
class Game:
    names: tuple
    values: tuple
    support: tuple
    method: str
    predictions: int

    def require_complete(self):
        holes = tuple(i for i, value in enumerate(self.values) if value is None)
        if holes:
            raise UnsupportedCoalition(f'background gives zero support to masks {holes[:8]}')
        return self.values
