"""Track per-feature signed ranges and rank agreement across explanations."""
def stability(explanations):
    explanations = tuple(explanations)
    if not explanations:
        raise ValueError('no explanations supplied')
    names = tuple(name for name, _ in explanations[0].effects)
    if any(tuple(n for n, _ in e.effects) != names or e.method != explanations[0].method for e in explanations):
        raise ValueError('cannot compare explanations with different semantics')
    effects = [[score for _, score in e.effects] for e in explanations]
    ranges = [(name, min(column), max(column)) for name, column in zip(names, zip(*effects))]
    orders = [tuple(sorted(range(len(names)), key=lambda i: (-abs(row[i]), names[i]))) for row in effects]
    return tuple(ranges), all(row == orders[0] for row in orders)
