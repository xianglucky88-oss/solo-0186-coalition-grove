"""Public fixed-point device contract and deterministic deployed scoring.

The device keeps one accumulator.  It starts at a published value and, after
every retained tree, adds a leaf value that lies on a published rational grid
and then clamps the accumulator to a published per-tree range.  All scoring is
a pure function of the deployed model and the input row, so the same real
request gets the same per-tree scores whether it is processed alone, in one
large batch or in arbitrary batch splits.
"""
from dataclasses import dataclass
from fractions import Fraction

from .tree import Leaf, Split
from .values import number


def grid_floor(value, step):
    """Greatest grid coefficient ``k`` with ``k * step <= value``."""
    return int(value // step)


def clamp_value(value, lower, upper):
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


def _rational(value, name):
    value = number(value)
    if value <= 0 and name == 'step':
        raise ValueError('device step must be positive')
    return value


@dataclass(frozen=True)
class DeviceSpec:
    step: object
    start: object
    lower: object
    upper: object
    leaf_budget: int
    tree_bounds: tuple = ()

    def __post_init__(self):
        step = _rational(self.step, 'step')
        start = number(self.start)
        lower = number(self.lower)
        upper = number(self.upper)
        if type(self.leaf_budget) is not int or self.leaf_budget < 1:
            raise ValueError('leaf budget must be a positive integer')
        if lower > upper:
            raise ValueError('device lower bound exceeds upper bound')
        bounds = tuple((number(lo), number(hi)) for lo, hi in self.tree_bounds)
        for lo, hi in bounds:
            if lo > hi:
                raise ValueError('per-tree lower bound exceeds upper bound')
        # A fixed-point contract is only coherent when every published level is
        # reachable on the leaf-value grid.
        levels = [start, lower, upper]
        levels.extend(value for pair in bounds for value in pair)
        if any(level % step != 0 for level in levels):
            raise ValueError('device levels must be multiples of the leaf step')
        object.__setattr__(self, 'step', step)
        object.__setattr__(self, 'start', start)
        object.__setattr__(self, 'lower', lower)
        object.__setattr__(self, 'upper', upper)
        object.__setattr__(self, 'tree_bounds', bounds)

    def bounds_for(self, tree_index):
        if tree_index < len(self.tree_bounds):
            return self.tree_bounds[tree_index]
        return self.lower, self.upper

    def as_record(self):
        return {
            'step': str(self.step),
            'start': str(self.start),
            'lower': str(self.lower),
            'upper': str(self.upper),
            'leaf_budget': self.leaf_budget,
            'tree_bounds': [[str(lo), str(hi)] for lo, hi in self.tree_bounds],
        }

    @classmethod
    def from_record(cls, record):
        return cls(Fraction(record['step']), Fraction(record['start']),
                   Fraction(record['lower']), Fraction(record['upper']),
                   int(record['leaf_budget']),
                   tuple((Fraction(lo), Fraction(hi))
                         for lo, hi in record.get('tree_bounds', ())))


@dataclass(frozen=True)
class TreeStep:
    tree_index: int
    leaf_position: int
    coefficient: int
    added: object
    score: object


@dataclass(frozen=True)
class DeviceTrace:
    steps: tuple
    final: object


def _count_leaves(node):
    if isinstance(node, Leaf):
        return 1
    return _count_leaves(node.left) + _count_leaves(node.right)


def leaf_position_at(root, values):
    """In-order deployed leaf position reached by a normalized row."""
    node = root
    position = 0
    while isinstance(node, Split):
        if node.goes_left(values[node.feature]):
            node = node.left
        else:
            position += _count_leaves(node.left)
            node = node.right
    return position


@dataclass(frozen=True)
class DeployedTree:
    origin_index: int
    root: object
    coefficients: tuple
    step: object

    def __post_init__(self):
        if type(self.origin_index) is not int or self.origin_index < 0:
            raise ValueError('origin tree index must be nonnegative')
        if not isinstance(self.root, (Leaf, Split)):
            raise TypeError('deployed tree needs a threshold tree root')
        coefficients = tuple(int(k) for k in self.coefficients)
        if len(coefficients) != _count_leaves(self.root):
            raise ValueError('one grid coefficient per deployed leaf is required')
        step = number(self.step)
        leaf_scores = []

        def collect(node):
            if isinstance(node, Leaf):
                leaf_scores.append(node.score)
            else:
                collect(node.left)
                collect(node.right)

        collect(self.root)
        if any(score != step * coefficient
               for score, coefficient in zip(leaf_scores, coefficients)):
            raise ValueError('leaf score must equal step times its coefficient')
        object.__setattr__(self, 'coefficients', coefficients)
        object.__setattr__(self, 'step', step)

    @property
    def leaf_count(self):
        return len(self.coefficients)

    def as_record(self):
        def encode(node):
            if isinstance(node, Leaf):
                return {'node': 'leaf', 'k': grid_floor(node.score, self.step)}
            return {'node': 'split', 'feature': node.feature,
                    'threshold': str(node.threshold),
                    'missing_left': node.missing_left,
                    'left': encode(node.left), 'right': encode(node.right)}

        return {'origin_index': self.origin_index, 'root': encode(self.root)}

    @classmethod
    def from_record(cls, record, step):
        def decode(node):
            if node['node'] == 'leaf':
                return Leaf(step * int(node['k']))
            return Split(int(node['feature']), Fraction(node['threshold']),
                         decode(node['left']), decode(node['right']),
                         bool(node['missing_left']))

        root = decode(record['root'])
        coefficients = []

        def read(node):
            if isinstance(node, Leaf):
                coefficients.append(grid_floor(node.score, step))
            else:
                read(node.left)
                read(node.right)

        read(root)
        return cls(int(record['origin_index']), root, tuple(coefficients), step)


@dataclass(frozen=True)
class DeployedModel:
    schema: object
    spec: DeviceSpec
    trees: tuple

    def __post_init__(self):
        trees = tuple(tree if isinstance(tree, DeployedTree) else DeployedTree(
            tree[0], tree[1], tree[2], self.spec.step) for tree in self.trees)
        if any(tree.step != self.spec.step for tree in trees):
            raise ValueError('every deployed tree must use the device grid step')
        if sum(tree.leaf_count for tree in trees) > self.spec.leaf_budget:
            raise ValueError('deployed model exceeds the public leaf budget')
        origins = [tree.origin_index for tree in trees]
        if origins != list(range(len(trees))):
            raise ValueError('deployed trees must preserve the original tree order')
        object.__setattr__(self, 'trees', trees)

    @property
    def total_leaves(self):
        return sum(tree.leaf_count for tree in self.trees)

    def trace_normalized(self, values):
        accumulator = self.spec.start
        steps = []
        for tree_index, tree in enumerate(self.trees):
            position = leaf_position_at(tree.root, values)
            coefficient = tree.coefficients[position]
            added = self.spec.step * coefficient
            lower, upper = self.spec.bounds_for(tree_index)
            accumulator = clamp_value(accumulator + added, lower, upper)
            steps.append(TreeStep(tree_index, position, coefficient, added, accumulator))
        return DeviceTrace(tuple(steps), accumulator)

    def score_normalized(self, values):
        return self.trace_normalized(values).final

    def score(self, values):
        return self.score_normalized(self.schema.normalize(values))

    def score_batch(self, rows):
        """Score any iterable of rows through the same pure per-row function."""
        return tuple(self.score(row) for row in rows)

    def as_record(self):
        return {
            'features': self.schema.names,
            'spec': self.spec.as_record(),
            'trees': [tree.as_record() for tree in self.trees],
            'total_leaves': self.total_leaves,
        }

    @classmethod
    def from_record(cls, record):
        from .schema import Schema
        schema = Schema(tuple(record['features']))
        spec = DeviceSpec.from_record(record['spec'])
        trees = tuple(DeployedTree.from_record(tree, spec.step)
                      for tree in record['trees'])
        model = cls(schema, spec, trees)
        if model.total_leaves != int(record['total_leaves']):
            raise ValueError('deployed model leaf count record is inconsistent')
        return model
