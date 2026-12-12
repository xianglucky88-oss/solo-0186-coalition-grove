"""Exact deployment fitting under leaf budget, grid and clipping constraints.

The search is deliberately exhaustive over the finite deployment space:
every ancestor-closed pruning within the total leaf budget, and every legal
grid assignment to the leaves each pruning actually reaches. A candidate is
compliant only when, for every named population with positive total weight,
the clipping-aware device scores reproduce that population's original
weighted mean exactly. Among all compliant candidates the weighted squared
difference against the original precise scores is minimized with exact
rational arithmetic. Deterministic canonical keys resolve ties, so one model
always produces the same per-row score regardless of batch boundaries.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from .prune import (DeployedModel, device_route, materialize,
                    signature_device_leaves, structure_options)


@dataclass(frozen=True)
class Refusal:
    """Explicit deployment rejection with machine-readable reasons."""

    reasons: tuple
    leaf_budget: int
    candidate_structures: int
    grid_assignments_evaluated: int


@dataclass(frozen=True)
class FitResult:
    model: DeployedModel
    weighted_squared_error: Fraction
    candidate_structures: int
    compliant_candidates: int
    grid_assignments_evaluated: int
    population_means: dict
    calibration_digest: str


def device_score_trace(ensemble, convention, model, values):
    """Reference device run: public start plus score after every tree."""
    accumulator = convention.start
    steps = [accumulator]
    for tree, levels in zip(model.trees, model.values):
        leaf_index = device_route(tree, values)
        accumulator = convention.clip(accumulator + levels[leaf_index])
        steps.append(accumulator)
    return tuple(steps)


def _signature_tracks(convention, signatures, signature_leaves, value_levels):
    """Final clipped device score for every observed routing signature."""
    tracks = {}
    for signature, leaves in signature_leaves.items():
        accumulator = convention.start
        for leaf_index, levels in zip(leaves, value_levels):
            accumulator = convention.clip(accumulator + levels[leaf_index])
        tracks[signature] = accumulator
    return tracks


def fit_compressed(ensemble, convention, merged, leaf_budget, calibration_digest):
    """Fit the exact optimum, or return :class:`Refusal` when nothing complies."""
    if type(leaf_budget) is not int or leaf_budget < 1:
        raise ValueError('leaf_budget must be a positive integer')
    if merged.convention_digest != convention.digest:
        raise ValueError('calibration was built under a different device convention')
    if merged.global_mass.weight <= 0:
        return Refusal(('no positive-weight calibration row',), leaf_budget, 0, 0)

    signatures = tuple(sorted(merged.signature_mass))
    signature_weight = {s: merged.signature_mass[s].weight for s in signatures}
    signature_score = {
        s: merged.signature_mass[s].weighted_score / merged.signature_mass[s].weight
        for s in signatures}
    positive_groups = tuple(sorted(
        name for name, mass in merged.group_mass.items() if mass.weight > 0))
    group_means = {
        name: merged.group_mass[name].weighted_score / merged.group_mass[name].weight
        for name in positive_groups}

    structures = structure_options(ensemble.trees, leaf_budget)
    if not structures:
        return Refusal(('leaf budget cannot keep one leaf per tree',),
                       leaf_budget, 0, 0)

    grid = convention.leaf_grid
    grid_index = {level: i for i, level in enumerate(grid)}
    best_key = None
    best_wse = None
    best_payload = None
    compliant = 0
    assignments_evaluated = 0

    for structure in structures:
        device_trees = tuple(materialize(skeleton, root)
                             for skeleton, (_, root) in zip(structure, ensemble.trees))
        signature_leaves = signature_device_leaves(device_trees, signatures)
        used_leaves = [sorted({leaves[t] for leaves in signature_leaves.values()})
                       for t in range(len(device_trees))]
        choice_spans = [len(indices) for indices in used_leaves]
        total_choices = sum(choice_spans)

        for grid_choices in product(range(len(grid)), repeat=total_choices):
            assignments_evaluated += 1
            value_levels = []
            cursor = 0
            for tree, reached in zip(device_trees, used_leaves):
                levels = [grid[0]] * tree.leaf_count
                for leaf_index in reached:
                    levels[leaf_index] = grid[grid_choices[cursor]]
                    cursor += 1
                value_levels.append(tuple(levels))
            value_levels = tuple(value_levels)
            tracks = _signature_tracks(convention, signatures, signature_leaves,
                                       value_levels)

            feasible = True
            for name in positive_groups:
                cells = merged.group_signature_mass.get(name, {})
                total = sum(cells[s].weight for s in signatures if s in cells)
                if total != merged.group_mass[name].weight:
                    feasible = False
                    break
                weighted_device = sum(cells[s].weight * tracks[s]
                                      for s in signatures if s in cells)
                if weighted_device != group_means[name] * total:
                    feasible = False
                    break
            if not feasible:
                continue
            compliant += 1

            wse = sum(signature_weight[s] * (tracks[s] - signature_score[s]) ** 2
                      for s in signatures)
            value_key = tuple(tuple(grid_index[level] for level in levels)
                              for levels in value_levels)
            canonical = (structure, value_key)
            if (best_wse is None or wse < best_wse
                    or (wse == best_wse and canonical < best_key)):
                best_wse = wse
                best_key = canonical
                best_payload = (device_trees, value_levels)

    if best_payload is None:
        return Refusal(
            ('no grid assignment restores every positive-weight population mean',),
            leaf_budget, len(structures), assignments_evaluated)

    device_trees, value_levels = best_payload
    model = DeployedModel(
        convention.digest, device_trees, value_levels, best_key[0], best_key[1])
    return FitResult(model, best_wse, len(structures), compliant,
                     assignments_evaluated, group_means, calibration_digest)
