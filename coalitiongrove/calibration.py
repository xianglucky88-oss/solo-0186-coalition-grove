"""Calibration batches and mergeable, source-free calibration statistics.

A station owns its calibration rows locally.  The exchangeable statistics hold
only additive aggregates indexed by model-derived routing signatures (leaf
positions, never feature values) and by cohort label: total weight and weighted
original-score sums.  They contain no sample keys, no feature rows and no member
lists, and two independently produced statistics merge by plain addition in any
order.
"""
from dataclasses import dataclass
from fractions import Fraction

from .tree import Leaf, Split
from .values import number

_SIG_SEP = '-'
_PAIR_SEP = '|'


@dataclass(frozen=True)
class CalibrationRow:
    key: str
    values: tuple
    weight: object = 1
    cohorts: tuple = ()

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key:
            raise ValueError('calibration row key must be a nonempty string')
        if not isinstance(self.cohorts, (tuple, list)):
            raise TypeError('cohorts must be a tuple of labels')
        cohorts = tuple(self.cohorts)
        if any(not isinstance(label, str) or not label for label in cohorts):
            raise ValueError('cohort labels must be nonempty strings')
        object.__setattr__(self, 'cohorts', cohorts)
        object.__setattr__(self, 'weight', number(self.weight))
        if self.weight < 0:
            raise ValueError('calibration weights must be nonnegative')


@dataclass(frozen=True)
class CalibrationBatch:
    schema: object
    rows: tuple

    def __post_init__(self):
        rows = tuple(CalibrationRow(row.key, self.schema.normalize(row.values),
                                    row.weight, tuple(row.cohorts))
                     for row in self.rows)
        keys = [row.key for row in rows]
        if len(set(keys)) != len(keys):
            raise ValueError('calibration row keys must be distinct')
        object.__setattr__(self, 'rows', rows)

    def positive_rows(self):
        return tuple(row for row in self.rows if row.weight > 0)


def routing_signature(model, values):
    """Original-model in-order leaf position per retained tree."""
    return signature_of_row(model, values)


def signature_of_row(model, values):
    # Leaf objects may be shared across positions, so leaf identity is tracked
    # by an in-order counter carried during the walk rather than by object id.
    signature = []
    for _, root in model.trees:
        node = root
        ordinal = 0
        while isinstance(node, Split):
            if node.goes_left(values[node.feature]):
                node = node.left
            else:
                ordinal += _subtree_leaves(node.left)
                node = node.right
        signature.append(ordinal)
    return tuple(signature)


def _subtree_leaves(node):
    if isinstance(node, Leaf):
        return 1
    return _subtree_leaves(node.left) + _subtree_leaves(node.right)


@dataclass(frozen=True)
class CalibrationStats:
    features: tuple
    total_weight: object
    group_weight: dict
    group_original_sum: dict
    cohort_weight: dict
    cohort_original_sum: dict
    cohort_group_weight: dict
    cohort_group_original_sum: dict

    def __post_init__(self):
        object.__setattr__(self, 'features', tuple(self.features))
        for name, mapping in (('group_weight', self.group_weight),
                              ('group_original_sum', self.group_original_sum),
                              ('cohort_weight', self.cohort_weight),
                              ('cohort_original_sum', self.cohort_original_sum),
                              ('cohort_group_weight', self.cohort_group_weight),
                              ('cohort_group_original_sum', self.cohort_group_original_sum)):
            object.__setattr__(self, name, {key: number(value) for key, value in mapping.items()})
        object.__setattr__(self, 'total_weight', number(self.total_weight))

    def positive_cohorts(self):
        return frozenset(label for label, weight in self.cohort_weight.items() if weight > 0)

    def merge(self, other):
        if self.features != other.features:
            raise ValueError('statistics were built under different feature orders')

        def add(first, second):
            result = dict(first)
            for key, value in second.items():
                result[key] = result.get(key, 0) + value
            return result

        return CalibrationStats(
            self.features,
            self.total_weight + other.total_weight,
            add(self.group_weight, other.group_weight),
            add(self.group_original_sum, other.group_original_sum),
            add(self.cohort_weight, other.cohort_weight),
            add(self.cohort_original_sum, other.cohort_original_sum),
            add(self.cohort_group_weight, other.cohort_group_weight),
            add(self.cohort_group_original_sum, other.cohort_group_original_sum),
        )

    def as_record(self):
        return {
            'features': self.features,
            'total_weight': str(self.total_weight),
            'groups': {_encode_key(sig, 'sig'):
                       [str(self.group_weight[sig]), str(self.group_original_sum[sig])]
                       for sig in self.group_weight},
            'cohorts': {label: [str(self.cohort_weight[label]),
                                str(self.cohort_original_sum[label])]
                        for label in self.cohort_weight},
            'cohort_groups': {_encode_key(key, 'pair'):
                              [str(self.cohort_group_weight[key]),
                               str(self.cohort_group_original_sum[key])]
                              for key in self.cohort_group_weight},
        }

    @classmethod
    def from_record(cls, record):
        group_weight, group_original_sum = {}, {}
        for encoded, payload in record['groups'].items():
            sig = tuple(int(part) for part in encoded.split(_SIG_SEP))
            group_weight[sig] = Fraction(payload[0])
            group_original_sum[sig] = Fraction(payload[1])
        cohort_weight, cohort_original_sum = {}, {}
        for label, payload in record['cohorts'].items():
            cohort_weight[label] = Fraction(payload[0])
            cohort_original_sum[label] = Fraction(payload[1])
        cohort_group_weight, cohort_group_original_sum = {}, {}
        for encoded, payload in record['cohort_groups'].items():
            label, sig_text = encoded.split(_PAIR_SEP, 1)
            sig = tuple(int(part) for part in sig_text.split(_SIG_SEP))
            cohort_group_weight[(label, sig)] = Fraction(payload[0])
            cohort_group_original_sum[(label, sig)] = Fraction(payload[1])
        return cls(tuple(record['features']), Fraction(record['total_weight']),
                   group_weight, group_original_sum, cohort_weight,
                   cohort_original_sum, cohort_group_weight, cohort_group_original_sum)


def _encode_key(key, kind):
    if kind == 'sig':
        return _SIG_SEP.join(str(part) for part in key)
    label, sig = key
    return label + _PAIR_SEP + _SIG_SEP.join(str(part) for part in sig)


def build_stats(model, batch):
    """Build local additive statistics without retaining any source row."""
    if model.schema.names != batch.schema.names:
        raise ValueError('model schema and calibration batch disagree')
    group_weight, group_original_sum = {}, {}
    cohort_weight, cohort_original_sum = {}, {}
    cohort_group_weight, cohort_group_original_sum = {}, {}
    total_weight = 0
    for row in batch.rows:
        if row.weight <= 0:
            continue
        total_weight += row.weight
        original = model.predict_normalized(row.values)
        signature = signature_of_row(model, row.values)
        group_weight[signature] = group_weight.get(signature, 0) + row.weight
        group_original_sum[signature] = group_original_sum.get(signature, 0) + row.weight * original
        for label in row.cohorts:
            cohort_weight[label] = cohort_weight.get(label, 0) + row.weight
            cohort_original_sum[label] = cohort_original_sum.get(label, 0) + row.weight * original
            pair = (label, signature)
            cohort_group_weight[pair] = cohort_group_weight.get(pair, 0) + row.weight
            cohort_group_original_sum[pair] = (
                cohort_group_original_sum.get(pair, 0) + row.weight * original)
    return CalibrationStats(
        model.schema.names, total_weight, group_weight, group_original_sum,
        cohort_weight, cohort_original_sum, cohort_group_weight,
        cohort_group_original_sum)
