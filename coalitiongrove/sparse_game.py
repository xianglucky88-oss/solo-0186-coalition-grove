"""Exact replacement explanations without materializing the coalition table."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from .path_dividends import ExpansionBudget, add_term, predicates
from .reference import support
from .route_signature import Routing


@dataclass(frozen=True)
class SparseExplanation:
    names: tuple
    dividends: tuple
    contributions: tuple
    interactions: tuple
    route_groups: int
    visited_nodes: int
    term_updates: int

    def score(self, mask):
        if type(mask) is not int or not 0 <= mask < 1 << len(self.names):
            raise ValueError('coalition lies outside the feature schema')
        return sum((coefficient for required, coefficient in self.dividends if required & mask == required),
                   Fraction())

    @property
    def baseline(self):
        return self.score(0)

    @property
    def prediction(self):
        return self.score((1 << len(self.names)) - 1)


def allocate(width, dividends):
    contribution = [Fraction() for _ in range(width)]
    matrix = [[Fraction() for _ in range(width)] for _ in range(width)]
    for mask, score in dividends:
        if not mask:
            continue
        features = [i for i in range(width) if mask & (1 << i)]
        count = len(features)
        for feature in features:
            contribution[feature] += score / count
        if count > 1:
            share = score / (2 * (count - 1))
            for left, right in combinations(features, 2):
                matrix[left][right] += share
                matrix[right][left] += share
    for feature, row in enumerate(matrix):
        row[feature] = contribution[feature] - sum(row)
    return tuple(contribution), tuple(map(tuple, matrix))


def sparse_explain(model, instance, background, *, max_expansions=100000):
    """Compute one replacement game through weighted tree-path predicates."""
    if background.schema != model.schema:
        raise ValueError('model/reference schema mismatch')
    target = model.schema.normalize(instance)
    budget = ExpansionBudget(max_expansions)
    rows = support(background)
    terms = defaultdict(Fraction, {0: model.offset})
    group_count = 0
    for coefficient, root in model.trees:
        if not coefficient:
            continue
        routing = Routing.compile(root)
        actual = routing.signature(target)
        groups = routing.reference_signatures(rows)
        group_count += len(groups)
        for signature, mass in groups.items():
            for present, absent, leaf in predicates(routing, actual, signature, budget):
                add_term(terms, present, absent, coefficient * mass * leaf, budget)
    dividends = tuple((mask, value) for mask, value in sorted(terms.items()) if value)
    values, matrix = allocate(len(target), dividends)
    return SparseExplanation(model.schema.names, dividends, values, matrix,
                             group_count, budget.visited, budget.updates)
