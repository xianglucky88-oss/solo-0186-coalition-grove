"""Evaluate and validate tree paths without recursive traversal."""
from .tree import Leaf, Split


def trace(root, values):
    steps = []
    while isinstance(root, Split):
        go_left = root.goes_left(values[root.feature])
        steps.append((root.feature, go_left, values[root.feature] is None))
        root = root.left if go_left else root.right
    return root.score, tuple(steps)


def feature_indices(root):
    todo, seen, features = [root], set(), set()
    while todo:
        node = todo.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, Split):
            features.add(node.feature)
            todo.extend((node.left, node.right))
        elif not isinstance(node, Leaf):
            raise TypeError('expected a threshold tree')
    return frozenset(features)
