"""Translate compatible leaf predicates into sparse Möbius coefficients."""
from .budget import WorkLimit


class ExpansionBudget:
    def __init__(self, limit):
        if type(limit) is not int or limit < 0:
            raise ValueError('expansion budget must be a nonnegative integer')
        self.limit = limit
        self.visited = self.updates = 0

    def visit(self):
        self._claim(1)
        self.visited += 1

    def expand(self, absent):
        count = 1 << absent.bit_count()
        self._claim(count)
        self.updates += count

    def _claim(self, size):
        if self.visited + self.updates + size > self.limit:
            raise WorkLimit('sparse attribution expansion budget exhausted')


def predicates(routing, observed, replacement, budget):
    stack = [(0, 0, 0)]
    while stack:
        index, present, absent = stack.pop()
        budget.visit()
        node, children = routing.nodes[index], routing.children[index]
        if children is None:
            yield present, absent, node.score
            continue
        marker = 1 << index
        real = children[0 if observed & marker else 1]
        other = children[0 if replacement & marker else 1]
        feature = 1 << node.feature
        if real == other or present & feature:
            stack.append((real, present, absent))
        elif absent & feature:
            stack.append((other, present, absent))
        else:
            stack.append((other, present, absent | feature))
            stack.append((real, present | feature, absent))


def add_term(terms, present, absent, score, budget):
    if not score:
        return
    budget.expand(absent)
    submask = absent
    while True:
        mask = present | submask
        delta = -score if submask.bit_count() % 2 else score
        terms[mask] += delta
        if not submask:
            return
        submask = (submask - 1) & absent
