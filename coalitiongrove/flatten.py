"""Recover per-tree weighted outputs and routes for a given instance."""
from .paths import trace


def per_tree(model, instance):
    values = model.schema.normalize(instance)
    routes = []
    for weight, root in model.trees:
        score, steps = trace(root, values)
        routes.append((weight * score, steps))
    return model.offset, tuple(routes)
