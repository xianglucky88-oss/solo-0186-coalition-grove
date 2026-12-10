"""Normalize finite rational feature and score values without implicit rounding."""
from fractions import Fraction
from math import isfinite


def number(value):
    if type(value) in (int, float) or isinstance(value, Fraction):
        if isinstance(value, float) and not isfinite(value):
            raise ValueError('non-finite value')
        return Fraction(value)
    raise TypeError('expected a rational number')


def row(values):
    return tuple(None if x is None else number(x) for x in values)
