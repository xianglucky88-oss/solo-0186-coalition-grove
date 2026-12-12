"""Prune threshold trees while keeping every surviving split verbatim.

A pruned tree keeps an ancestor-closed set of original internal nodes. Every
surviving :class:`~coalitiongrove.tree.Split` keeps its original feature,
threshold and missing-value direction; removed subtrees become device leaves
whose contributions are chosen later from the finite device grid. A pruned
tree therefore changes only *where leaves are* and *what leaves contribute*,
never a routing rule or the tree order.
"""
from dataclasses import dataclass
from fractions import Fraction

from .tree import Leaf, Split
from .device import digest


# A pruned skeleton is a nested tuple:
#   ('leaf', original_node_index, tuple(original leaf indices covered))
#   ('split', original_node_index, left_skeleton, right_skeleton)
def _original_indices(root):
    """Map every original node object to a stable preorder index."""
    indices = {}
    todo = [root]
    counter = 0
    while todo:
        node = todo.pop()
        if id(node) in indices:
            continue
        indices[id(node)] = counter
        counter += 1
        if isinstance(node, Split):
            todo.extend((node.right, node.left))
        elif not isinstance(node, Leaf):
            raise TypeError('expected a threshold tree')
    return indices


def original_leaf_indices(root):
    """Left-to-right original leaf indices for a tree."""
    return tuple(range(len(_covered_leaves(root))))


def original_leaf_position(root, leaf):
    """Left-to-right position of an original leaf object, independent of score."""
    for position, current in enumerate(_covered_leaves(root)):
        if current is leaf:
            return position
    raise ValueError('leaf is not part of the original tree')


def route_original_leaf(root, values):
    """Return the reached original leaf object using the original routing rules."""
    node = root
    while isinstance(node, Split):
        node = node.left if node.goes_left(values[node.feature]) else node.right
    if not isinstance(node, Leaf):
        raise AssertionError('routing did not end at an original leaf')
    return node


def _covered_leaves(node):
    """Original leaf positions covered by a subtree, in left-to-right order."""
    found, todo = [], [node]
    while todo:
        current = todo.pop()
        if isinstance(current, Leaf):
            found.append(current)
        elif isinstance(current, Split):
            todo.extend((current.right, current.left))
        else:
            raise TypeError('expected a threshold tree')
    found.reverse()
    return found


def _all_nodes(root):
    """Every node in preorder, matching :func:`_original_indices`."""
    nodes, todo = [], [root]
    while todo:
        node = todo.pop()
        nodes.append(node)
        if isinstance(node, Split):
            todo.extend((node.right, node.left))
        elif not isinstance(node, Leaf):
            raise TypeError('expected a threshold tree')
    return nodes


def enumerate_prunings(root, max_leaves):
    """Enumerate every ancestor-closed pruning with at most ``max_leaves`` leaves.

    Each result is a canonical skeleton tuple. A one-leaf pruned tree is always
    included; the unpruned tree is included when its leaf count fits.
    """
    if type(max_leaves) is not int or max_leaves < 1:
        raise ValueError('max_leaves must be a positive integer')
    indices = _original_indices(root)
    leaf_position = {id(leaf): position
                     for position, leaf in enumerate(_covered_leaves(root))}

    def build(node, budget):
        position = indices[id(node)]
        if isinstance(node, Leaf):
            return [('leaf', position, (leaf_position[id(node)],))]
        options = [('leaf', position,
                    tuple(leaf_position[id(leaf)] for leaf in _covered_leaves(node)))]
        for left_leaves in range(1, budget):
            right_budget = budget - left_leaves
            for left in build(node.left, left_leaves):
                for right in build(node.right, right_budget):
                    options.append(('split', position, left, right))
        return options

    seen = set()
    unique = []
    for skeleton in build(root, max_leaves):
        if skeleton not in seen:
            seen.add(skeleton)
            unique.append(skeleton)
    return tuple(unique)


@dataclass(frozen=True)
class DeviceLeaf:
    """A pruned leaf identified by its device-tree position."""

    index: int
    covered: tuple


@dataclass(frozen=True)
class DeviceSplit:
    """A surviving split carrying the original node's routing rule."""

    original_index: int
    feature: int
    threshold: Fraction
    missing_left: bool
    left: object
    right: object

    def goes_left(self, value):
        return self.missing_left if value is None else value <= self.threshold


@dataclass(frozen=True)
class DeviceTree:
    """One pruned tree materialized for deployment."""

    root: object
    leaves: tuple
    leaf_count: int
    coverage: tuple

    def as_record(self):
        def emit(node):
            if isinstance(node, DeviceLeaf):
                return {'kind': 'leaf', 'index': node.index,
                        'covered': list(node.covered)}
            return {'kind': 'split', 'original_index': node.original_index,
                    'feature': node.feature, 'threshold': str(node.threshold),
                    'missing_left': node.missing_left,
                    'left': emit(node.left), 'right': emit(node.right)}
        return {'leaf_count': self.leaf_count, 'coverage': [list(c) for c in self.coverage],
                'root': emit(self.root)}


def device_route(tree, values):
    """Return the reached device leaf without consulting leaf contributions."""
    node = tree.root
    while isinstance(node, DeviceSplit):
        node = node.left if node.goes_left(values[node.feature]) else node.right
    if not isinstance(node, DeviceLeaf):
        raise AssertionError('device routing did not end at a device leaf')
    return node.index


def signature_device_leaves(device_trees, signatures):
    """Map each original routing signature to reached device leaf indices."""
    mapping = {}
    for signature in signatures:
        leaves = []
        for tree, original_leaf in zip(device_trees, signature):
            hit = None
            for leaf_index, covered in enumerate(tree.coverage):
                if original_leaf in covered:
                    if hit is not None:
                        raise AssertionError('device leaves overlap on an original leaf')
                    hit = leaf_index
            if hit is None:
                raise AssertionError('original leaf is not covered by the pruned tree')
            leaves.append(hit)
        mapping[signature] = tuple(leaves)
    return mapping


def materialize(skeleton, root):
    """Turn a skeleton plus the original tree into a validated device tree."""
    indices = _original_indices(root)
    by_index = {indices[id(node)]: node for node in _all_nodes(root)}
    leaf_position = {id(leaf): i for i, leaf in enumerate(_covered_leaves(root))}

    def build(part):
        kind, position = part[0], part[1]
        original = by_index[position]
        if kind == 'leaf':
            covered = part[2]
            expected = tuple(leaf_position[id(leaf)]
                             for leaf in _covered_leaves(original))
            if covered != expected:
                raise ValueError('pruned leaf coverage does not match the original tree')
            return DeviceLeaf(-1, covered)
        if not isinstance(original, Split):
            raise ValueError('skeleton split does not reference an original split')
        left, right = build(part[2]), build(part[3])
        return DeviceSplit(position, original.feature, original.threshold,
                           original.missing_left, left, right)

    device_root = build(skeleton)
    leaves = []

    def number(node):
        if isinstance(node, DeviceLeaf):
            object.__setattr__(node, 'index', len(leaves))
            leaves.append(node)
        else:
            number(node.left)
            number(node.right)

    number(device_root)
    coverage = tuple(leaf.covered for leaf in leaves)
    if any(leaf.index != i for i, leaf in enumerate(leaves)):
        raise AssertionError('device leaf numbering failed')
    return DeviceTree(device_root, tuple(leaves), len(leaves), coverage)


def structure_options(trees, max_total_leaves):
    """All per-tree pruning combinations inside the total leaf budget.

    ``trees`` is the ordered iterable of original roots. Every tree keeps at
    least one leaf, so an ensemble always preserves its original tree count and
    order. Options are returned in a stable enumeration order for deterministic
    tie-breaking.
    """
    roots = tuple(root for _, root in trees)
    if not roots:
        raise ValueError('at least one tree is required')
    if max_total_leaves < len(roots):
        return ()
    per_tree = [enumerate_prunings(root, max_total_leaves - len(roots) + 1)
                for root in roots]
    combinations = []

    def extend(prefix, tree_index, used):
        if tree_index == len(roots):
            combinations.append(prefix)
            return
        for skeleton in per_tree[tree_index]:
            leaves = _skeleton_leaf_count(skeleton)
            remaining_trees = len(roots) - tree_index - 1
            if used + leaves + remaining_trees <= max_total_leaves:
                extend(prefix + (skeleton,), tree_index + 1, used + leaves)

    extend((), 0, 0)
    return tuple(combinations)


def _skeleton_leaf_count(skeleton):
    if skeleton[0] == 'leaf':
        return 1
    return _skeleton_leaf_count(skeleton[2]) + _skeleton_leaf_count(skeleton[3])


@dataclass(frozen=True)
class DeployedModel:
    """The complete deployable artifact: ordered pruned trees and leaf values."""

    convention_digest: str
    trees: tuple
    values: tuple
    structure_key: tuple
    value_key: tuple

    def as_record(self):
        return {
            'convention_digest': self.convention_digest,
            'trees': [tree.as_record() for tree in self.trees],
            'values': [[str(level) for level in per_tree] for per_tree in self.values],
            'structure_key': [list(skeleton) for skeleton in self.structure_key],
            'value_key': [list(level) for level in self.value_key],
        }

    @classmethod
    def from_record(cls, record):
        def leaf(entry):
            return DeviceLeaf(entry['index'], tuple(entry['covered']))

        def node(entry):
            if entry['kind'] == 'leaf':
                return leaf(entry)
            return DeviceSplit(entry['original_index'], entry['feature'],
                               Fraction(entry['threshold']),
                               bool(entry['missing_left']),
                               node(entry['left']), node(entry['right']))

        trees = []
        for entry in record['trees']:
            root = node(entry['root'])
            leaves = []

            def collect(part):
                if isinstance(part, DeviceLeaf):
                    leaves.append(part)
                else:
                    collect(part.left)
                    collect(part.right)

            collect(root)
            coverage = tuple(part.covered for part in leaves)
            trees.append(DeviceTree(root, tuple(leaves), entry['leaf_count'], coverage))
        values = tuple(tuple(Fraction(level) for level in per_tree)
                       for per_tree in record['values'])
        structure_key = tuple(_decode_skeleton(part)
                              for part in record['structure_key'])
        value_key = tuple(tuple(level) for level in record['value_key'])
        return cls(record['convention_digest'], tuple(trees), values,
                   structure_key, value_key)

    @property
    def digest(self):
        return digest(self.as_record())

    @property
    def total_leaves(self):
        return sum(tree.leaf_count for tree in self.trees)


def _decode_skeleton(entry):
    if entry[0] == 'leaf':
        return ('leaf', entry[1], tuple(entry[2]))
    return ('split', entry[1],
            _decode_skeleton(entry[2]), _decode_skeleton(entry[3]))
