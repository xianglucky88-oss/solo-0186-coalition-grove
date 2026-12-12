"""Exact rational linear systems over the unknown leaf-score coordinates.

Every row records one linear equation ``coefficients . x = rhs``. The
reduced row echelon form is canonical, so equations arriving from shards in
any order produce the same row space and the same unique answer. A zero row
with a nonzero right-hand side marks the whole constraint set contradictory.

Retained leaf scores are pinned by unit equations, but those equations carry
no direction among the missing coordinates. Determinacy is therefore tested
on a separate basis spanning only the projections of the evidence onto the
unknown-coordinate subspace. Planning retest batches happens before their
measured totals exist, so that basis tracks coefficients alone and never a
right-hand side.
"""
from dataclasses import dataclass
from fractions import Fraction


def _eliminate(coefficients, basis):
    """Return the residual of coefficients against the stored RREF basis."""
    residual = list(coefficients)
    for row, pivot in basis:
        factor = residual[pivot]
        if factor == 0:
            continue
        residual = [a - factor * b for a, b in zip(residual, row, strict=True)]
    return tuple(residual)


def _insert(coefficients, basis):
    residual = _eliminate(coefficients, basis)
    if not any(residual):
        return basis
    pivot = next(i for i, value in enumerate(residual) if value != 0)
    scale = residual[pivot]
    residual = tuple(value / scale for value in residual)
    reduced = []
    for row, existing_pivot in basis:
        factor = row[pivot]
        if factor:
            row = tuple(a - factor * b for a, b in zip(row, residual, strict=True))
        reduced.append((row, existing_pivot))
    reduced.append((residual, pivot))
    reduced.sort(key=lambda item: item[1])
    return tuple(reduced)


def coefficient_basis(width, vectors):
    basis = ()
    for vector in vectors:
        vector = tuple(vector)
        if len(vector) != width:
            raise ValueError('vector width mismatch')
        if any(vector):
            basis = _insert(vector, basis)
    return basis


def _rref(rows):
    pivots = []
    row_count = len(rows)
    if not row_count:
        return rows, pivots
    width = len(rows[0][0])
    r = 0
    for column in range(width):
        pivot = next((i for i in range(r, row_count) if rows[i][0][column] != 0), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        scale = rows[r][0][column]
        rows[r] = (tuple(value / scale for value in rows[r][0]), rows[r][1] / scale)
        for i in range(row_count):
            if i == r or rows[i][0][column] == 0:
                continue
            factor = rows[i][0][column]
            rows[i] = (tuple(a - factor * b for a, b in zip(rows[i][0], rows[r][0], strict=True)),
                       rows[i][1] - factor * rows[r][1])
        pivots.append(column)
        r += 1
        if r == row_count:
            break
    return rows, tuple(pivots)


@dataclass(frozen=True)
class RationalSystem:
    width: int
    rows: tuple = ()
    pivots: tuple = ()
    basis: tuple = ()
    span_basis: tuple = ()
    unknown_positions: tuple = ()
    contradictory: bool = False

    @classmethod
    def build(cls, width, equations, unknown_positions=()):
        rows = []
        contradictory = False
        vectors = []
        unknown_positions = tuple(unknown_positions)
        for coefficients, rhs in equations:
            coefficients = tuple(coefficients)
            if len(coefficients) != width:
                raise ValueError('equation width mismatch')
            rhs = Fraction(rhs)
            if not any(coefficients):
                if rhs != 0:
                    contradictory = True
                continue
            rows.append((coefficients, rhs))
            vectors.append(coefficients)
        reduced, pivots = _rref(rows)
        if any(not any(coefficients) and rhs != 0 for coefficients, rhs in reduced):
            contradictory = True
        projection = [
            tuple(value if position in unknown_positions else 0
                  for position, value in enumerate(vector))
            for vector in vectors]
        return cls(width, tuple(reduced), pivots,
                   coefficient_basis(width, vectors),
                   coefficient_basis(width, projection),
                   unknown_positions, contradictory)

    def with_equations(self, equations):
        return RationalSystem.build(
            self.width,
            tuple((coefficients, rhs) for coefficients, rhs in self.rows) + tuple(equations),
            self.unknown_positions)

    def with_vectors(self, vectors):
        """Extend the unknown-coordinate span with future batch equations."""
        span_basis = self.span_basis
        basis = self.basis
        for vector in vectors:
            vector = tuple(vector)
            basis = _insert(vector, basis)
            projected = tuple(value if position in self.unknown_positions else 0
                              for position, value in enumerate(vector))
            span_basis = _insert(projected, span_basis)
        return RationalSystem(self.width, self.rows, self.pivots, basis,
                              span_basis, self.unknown_positions, self.contradictory)

    @property
    def rank(self):
        return len(self.pivots)

    def in_span(self, coefficients):
        """Membership in the evidence span projected onto unknown leaves."""
        projected = tuple(value if position in self.unknown_positions else 0
                          for position, value in enumerate(coefficients))
        if not any(projected):
            return True
        return not any(_eliminate(projected, self.span_basis))

    def value(self, coefficients):
        """Return the forced value of ``coefficients . x`` or None if free."""
        coefficients = tuple(coefficients)
        if len(coefficients) != self.width:
            raise ValueError('vector width mismatch')
        if not any(coefficients):
            return Fraction(0)
        if self.contradictory:
            return None
        residual = list(coefficients)
        result = Fraction(0)
        for row, pivot in zip(self.rows, self.pivots, strict=True):
            factor = residual[pivot]
            if factor == 0:
                continue
            residual = [a - factor * b for a, b in zip(residual, row[0], strict=True)]
            result += factor * row[1]
        if any(residual):
            return None
        return result
