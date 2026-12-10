"""Group reference rows by exactly the routing decisions a tree can observe."""
from collections import defaultdict
from dataclasses import dataclass
from .tree import Split


@dataclass(frozen=True)
class Routing:
    nodes: tuple
    children: tuple

    @classmethod
    def compile(cls, root):
        nodes, children, by_identity = [], [], {}
        pending = [root]
        while pending:
            node = pending.pop()
            identity = id(node)
            if identity in by_identity:
                continue
            by_identity[identity] = len(nodes)
            nodes.append(node)
            if isinstance(node, Split):
                pending.extend((node.right, node.left))
        for node in nodes:
            children.append((by_identity[id(node.left)], by_identity[id(node.right)])
                            if isinstance(node, Split) else None)
        return cls(tuple(nodes), tuple(children))

    def signature(self, values):
        return sum(1 << index for index, node in enumerate(self.nodes)
                   if self.children[index] is not None and node.goes_left(values[node.feature]))

    def reference_signatures(self, rows):
        weighted = defaultdict(int)
        for row, probability in rows:
            weighted[self.signature(row.values)] += probability
        return weighted
