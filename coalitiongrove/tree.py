"""Immutable threshold trees with explicit missing-value routing."""
from dataclasses import dataclass
from fractions import Fraction
from .values import number


@dataclass(frozen=True)
class Leaf:
    score: Fraction

    def __post_init__(self):
        object.__setattr__(self, 'score', number(self.score))


@dataclass(frozen=True)
class Split:
    feature: int
    threshold: Fraction
    left: object
    right: object
    missing_left: bool = True

    def __post_init__(self):
        if type(self.feature) is not int or self.feature < 0:
            raise ValueError('feature index must be nonnegative')
        if not isinstance(self.left, (Leaf, Split)) or not isinstance(self.right, (Leaf, Split)):
            raise TypeError('invalid tree child')
        object.__setattr__(self, 'threshold', number(self.threshold))

    def goes_left(self, value):
        return self.missing_left if value is None else value <= self.threshold
