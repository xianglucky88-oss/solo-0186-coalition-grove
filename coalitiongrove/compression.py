"""Exact deployment of a threshold ensemble onto a constrained fixed device.

The retained structure is a pruning of each original tree: tree order, every
retained split threshold, feature and missing-value branch are untouched, and a
pruned subtree collapses to one leaf.  Leaf values are device grid points and
the accumulator follows the published start/grid/clamp contract exactly.

For every positive-weight cohort, including overlapping ones, the deployed
weighted mean must equal the original weighted mean exactly.  Among all
compliant prunings and grid assignments the solver minimizes the exact weighted
squared difference of positive-weight sample scores.  When no compliant model
exists it raises ``DeploymentRejected`` rather than publishing anything.
"""
from dataclasses import dataclass
from fractions import Fraction

from .calibration import CalibrationStats
from .device import DeployedModel, DeployedTree, DeviceSpec, grid_floor
from .tree import Leaf, Split


class DeploymentRejected(Exception):
    """Raised when no structure and grid assignment meets every contract."""


@dataclass(frozen=True)
class DeploymentResult:
    model: DeployedModel
    total_leaves: int
    weighted_squared_error: object
    cohort_means: dict
    original_cohort_means: dict
    total_weight: object

    def verify(self):
        return self.weighted_squared_error >= 0 and all(
            self.cohort_means[label] == self.original_cohort_means[label]
            for label in self.cohort_means)


def _count_leaves(node):
    if isinstance(node, Leaf):
        return 1
    return _count_leaves(node.left) + _count_leaves(node.right)


def _assign_grid_leaves(root, coefficients, step):
    """Rebuild a structural tree assigning each in-order leaf its grid score."""
    index = 0

    def build(node):
        nonlocal index
        if isinstance(node, Leaf):
            leaf = Leaf(step * coefficients[index])
            index += 1
            return leaf
        return Split(node.feature, node.threshold,
                     build(node.left), build(node.right), node.missing_left)

    return build(root)


def _prunings(root):
    """All structural prunings of one tree.

    Each option is ``(root, leaf_count, mapping)`` where ``mapping[i]`` is the
    deployed in-order leaf position reached by a row reaching original
    in-order leaf ``i``.  Leaf objects may be shared in the source model, so
    the mapping is built structurally from subtree ranges, never from object
    identity, and every returned structure owns fresh placeholder leaf nodes.
    """

    def build(node):
        if isinstance(node, Leaf):
            return ((Leaf(0), 1, (0,)),)
        left_width = _count_leaves(node.left)
        right_width = _count_leaves(node.right)
        options = []
        # Collapse the whole subtree to one placeholder leaf; its final score is
        # assigned on the device grid only after the exact solve.
        options.append((Leaf(0), 1, (0,) * (left_width + right_width)))
        for left_root, left_count, left_map in build(node.left):
            for right_root, right_count, right_map in build(node.right):
                mapping = tuple(left_map) + tuple(position + left_count
                                                  for position in right_map)
                options.append((Split(node.feature, node.threshold,
                                      left_root, right_root, node.missing_left),
                                left_count + right_count, mapping))
        return tuple(options)

    return build(root)


def _grid_domain(spec, tree_index):
    lower, upper = spec.bounds_for(tree_index)
    # Every clamp-relevant level is a grid multiple by DeviceSpec validation.
    return grid_floor(lower - spec.start, spec.step), grid_floor(upper - spec.start, spec.step)


def _structure_key(root):
    if isinstance(root, Leaf):
        return (0,)
    return (1, root.feature, str(root.threshold), root.missing_left,
            _structure_key(root.left), _structure_key(root.right))


def compress_model(model, spec, stats, *, max_domain_width=4096):
    if not isinstance(spec, DeviceSpec):
        raise TypeError('a DeviceSpec is required')
    if not isinstance(stats, CalibrationStats):
        raise TypeError('mergeable CalibrationStats are required')
    if stats.features != model.schema.names:
        raise ValueError('statistics feature order does not match the model')
    tree_count = len(model.trees)
    if len(spec.tree_bounds) not in (0, tree_count):
        raise ValueError('per-tree bounds must be omitted or given for every tree')
    if tree_count > spec.leaf_budget:
        raise DeploymentRejected('device cannot hold even one leaf per retained tree')

    options_per_tree = []
    for index, (_, root) in enumerate(model.trees):
        options = [option for option in _prunings(root)
                   if option[1] <= spec.leaf_budget]
        if not options:
            raise DeploymentRejected(f'tree {index} has no deployable pruning')
        options.sort(key=lambda option: (option[1], _structure_key(option[0])))
        options_per_tree.append(options)

    domains = [_grid_domain(spec, index) for index in range(tree_count)]
    if any(high - low + 1 > max_domain_width for low, high in domains):
        raise DeploymentRejected('grid domain wider than the exact solver limit')
    bands = [spec.bounds_for(index) for index in range(tree_count)]
    step = spec.step

    signatures = tuple(sorted(sig for sig, weight in stats.group_weight.items() if weight > 0))
    group_count = len(signatures)
    group_weight = [stats.group_weight[sig] for sig in signatures]
    group_original_mean = [stats.group_original_sum[sig] / stats.group_weight[sig]
                           for sig in signatures]
    cohort_labels = tuple(sorted(label for label, weight in stats.cohort_weight.items()
                                 if weight > 0))
    target_mass = {label: stats.cohort_original_sum[label] for label in cohort_labels}
    membership = tuple(
        frozenset(label for label in cohort_labels
                  if stats.cohort_group_weight.get((label, sig), 0) > 0)
        for sig in signatures)
    cg_weight = {(label, sig): stats.cohort_group_weight.get((label, sig), 0)
                 for label in cohort_labels for sig in signatures}

    # Precompute the exact reachable final interval for every (tree index,
    # accumulator) the search can actually hold.  The transform is monotone, so
    # each suffix is evaluated once per distinct grid value instead of once per
    # search node.
    reachable_cache = [dict() for _ in range(tree_count + 1)]

    def reachable_interval(tree_index, accumulator):
        cache = reachable_cache[tree_index]
        if accumulator in cache:
            return cache[accumulator]
        if tree_index == tree_count:
            result = (accumulator, accumulator)
        else:
            band_low, band_high = bands[tree_index]
            k_low, k_high = domains[tree_index]
            after_low = min(max(accumulator + step * k_low, band_low), band_high)
            after_high = min(max(accumulator + step * k_high, band_low), band_high)
            next_low, _ = reachable_interval(tree_index + 1, after_low)
            _, next_high = reachable_interval(tree_index + 1, after_high)
            result = (next_low, next_high)
        cache[accumulator] = result
        return result

    accumulators = [spec.start for _ in signatures]
    chosen_structures = [None] * tree_count
    chosen_assignments = [None] * tree_count
    best = [None]  # (error, assignments tuple, structures tuple, finals tuple)

    def structure_dfs(tree_index, leaves_used):
        if best[0] is not None and best[0][0] == 0:
            return
        if tree_index == tree_count:
            assignment_dfs(0)
            return
        for root, leaf_count, mapping in options_per_tree[tree_index]:
            if leaves_used + leaf_count > spec.leaf_budget:
                continue
            needed_later = sum(options_per_tree[i][0][1]
                               for i in range(tree_index + 1, tree_count))
            if leaves_used + leaf_count + needed_later > spec.leaf_budget:
                continue
            chosen_structures[tree_index] = (root, leaf_count, mapping)
            structure_dfs(tree_index + 1, leaves_used + leaf_count)

    def boundary_feasible(tree_index, pending_groups=()):
        """Exact reachable-interval pruning on WSE and every cohort mass.

        ``tree_index`` is the next tree whose value is still free.  Groups in
        ``pending_groups`` have not received their leaf value inside the tree
        currently being assigned, so their interval starts one tree earlier and
        still spans that tree's full grid domain.
        """
        pending = frozenset(pending_groups)
        intervals = []
        for g in range(group_count):
            if g in pending:
                intervals.append(reachable_interval(tree_index, accumulators[g]))
            else:
                intervals.append(reachable_interval(tree_index + 1, accumulators[g]))
        if best[0] is not None:
            lower_bound = Fraction(0)
            for g in range(group_count):
                lo, hi = intervals[g]
                distance = 0
                if group_original_mean[g] < lo:
                    distance = lo - group_original_mean[g]
                elif group_original_mean[g] > hi:
                    distance = group_original_mean[g] - hi
                lower_bound += group_weight[g] * distance ** 2
            if lower_bound >= best[0][0]:
                return False
        for label in cohort_labels:
            mass_low = mass_high = Fraction(0)
            for g in range(group_count):
                if label not in membership[g]:
                    continue
                w = cg_weight[(label, signatures[g])]
                lo, hi = intervals[g]
                mass_low += w * lo
                mass_high += w * hi
            if not (mass_low <= target_mass[label] <= mass_high):
                return False
        return True

    def assignment_dfs(tree_index):
        if best[0] is not None and best[0][0] == 0:
            return
        if tree_index == tree_count:
            finals = tuple(accumulators)
            for label in cohort_labels:
                mass = sum(cg_weight[(label, signatures[g])] * finals[g]
                           for g in range(group_count) if label in membership[g])
                if mass != target_mass[label]:
                    return
            error = sum(group_weight[g] * (finals[g] - group_original_mean[g]) ** 2
                        for g in range(group_count))
            structures = tuple(chosen_structures)
            assignments = tuple(tuple(values) for values in chosen_assignments)
            token = (error, assignments, structures, finals)
            if best[0] is None or token < best[0]:
                best[0] = token
            return
        root, leaf_count, mapping = chosen_structures[tree_index]
        touched = sorted({mapping[sig[tree_index]] for sig in signatures})
        assignment = [0] * leaf_count
        chosen_assignments[tree_index] = assignment
        lower, upper = bands[tree_index]
        low_k, high_k = domains[tree_index]
        previous = list(accumulators)
        # Tighten the global grid domain to coefficients that can land at least
        # one current accumulator inside the band; every coefficient outside
        # this window saturates every group identically and cannot be optimal.
        reachable_low = max(low_k, min(grid_floor(lower - previous[g], step)
                                       for g in range(group_count)))
        reachable_high = min(high_k, max(grid_floor(upper - previous[g], step)
                                         for g in range(group_count)))
        low_k, high_k = reachable_low, reachable_high
        # Reject the whole tree up front when no leaf grid choice can leave a
        # reachable path to every cohort target.  Every group is still pending.
        if not boundary_feasible(tree_index - 1, range(group_count)):
            return
        seen_states = set()
        assigned_groups = set()

        def leaf_dfs(position_index):
            if best[0] is not None and best[0][0] == 0:
                return
            if position_index == len(touched):
                if boundary_feasible(tree_index):
                    assignment_dfs(tree_index + 1)
                return
            position = touched[position_index]
            member_groups = [g for g, sig in enumerate(signatures)
                             if mapping[sig[tree_index]] == position]
            state_key = (position_index, tuple(accumulators))
            if state_key in seen_states:
                return
            seen_states.add(state_key)
            # Coefficients outside this window only saturate every member group
            # identically, so an optimum always exists inside the window.
            effective_low = max(low_k, min(grid_floor(lower - previous[g], step)
                                           for g in member_groups))
            effective_high = min(high_k, max(grid_floor(upper - previous[g], step)
                                             for g in member_groups))

            def candidate_rank(coefficient):
                added = step * coefficient
                penalty = 0
                for g in member_groups:
                    value = min(max(previous[g] + added, lower), upper)
                    penalty += group_weight[g] * (value - group_original_mean[g]) ** 2
                return penalty, coefficient

            pending = [g for g in range(group_count)
                       if g not in assigned_groups and g not in member_groups]
            for coefficient in sorted(range(effective_low, effective_high + 1),
                                      key=candidate_rank):
                assignment[position] = coefficient
                added = step * coefficient
                for g in member_groups:
                    accumulators[g] = min(max(previous[g] + added, lower), upper)
                # Prune as soon as even this partial assignment cannot reach
                # any cohort target or beat the incumbent.  Groups whose leaf is
                # still unassigned keep this tree's full grid domain reachable.
                if boundary_feasible(tree_index, pending):
                    assigned_groups.update(member_groups)
                    leaf_dfs(position_index + 1)
                    for g in member_groups:
                        assigned_groups.discard(g)
                for g in member_groups:
                    accumulators[g] = previous[g]
            assignment[position] = 0

        leaf_dfs(0)

    def greedy_seed():
        """Deterministically build one feasible solution to seed the incumbent.

        The same reachable intervals guide a depth-first walk that stops at the
        first assignment satisfying every cohort; its error is an upper bound
        the exact search can immediately prune against.
        """
        saved_structures = list(chosen_structures)
        saved_accumulators = list(accumulators)
        saved_assignments = list(chosen_assignments)

        def assign_seed(tree_index):
            if tree_index == tree_count:
                finals = tuple(accumulators)
                if all(sum(cg_weight[(label, signatures[g])] * finals[g]
                           for g in range(group_count) if label in membership[g])
                       == target_mass[label] for label in cohort_labels):
                    return finals
                return None
            _, leaf_count, mapping = chosen_structures[tree_index]
            lower, upper = bands[tree_index]
            low_k, high_k = domains[tree_index]
            previous = list(accumulators)
            assignment = [0] * leaf_count
            touched = sorted({mapping[sig[tree_index]] for sig in signatures})
            chosen_assignments[tree_index] = assignment
            seeded_groups = set()

            def leaf_seed(position_index):
                if position_index == len(touched):
                    if boundary_feasible(tree_index):
                        return assign_seed(tree_index + 1)
                    return None
                position = touched[position_index]
                member_groups = [g for g, sig in enumerate(signatures)
                                 if mapping[sig[tree_index]] == position]
                effective_low = max(low_k, min(grid_floor(lower - previous[g], step)
                                               for g in member_groups))
                effective_high = min(high_k, max(grid_floor(upper - previous[g], step)
                                                 for g in member_groups))

                def rank(coefficient):
                    added = step * coefficient
                    return sum(group_weight[g] *
                               (min(max(previous[g] + added, lower), upper)
                                - group_original_mean[g]) ** 2
                               for g in member_groups), coefficient

                pending = [g for g in range(group_count)
                           if g not in seeded_groups and g not in member_groups]
                for coefficient in sorted(range(effective_low, effective_high + 1), key=rank):
                    assignment[position] = coefficient
                    added = step * coefficient
                    for g in member_groups:
                        accumulators[g] = min(max(previous[g] + added, lower), upper)
                    if boundary_feasible(tree_index, pending):
                        seeded_groups.update(member_groups)
                        outcome = leaf_seed(position_index + 1)
                        if outcome is not None:
                            return outcome
                        for g in member_groups:
                            seeded_groups.discard(g)
                    for g in member_groups:
                        accumulators[g] = previous[g]
                assignment[position] = 0
                return None

            return leaf_seed(0)

        def structure_seed(tree_index, leaves_used):
            if tree_index == tree_count:
                return assign_seed(0)
            for root, leaf_count, mapping in options_per_tree[tree_index]:
                if leaves_used + leaf_count > spec.leaf_budget:
                    continue
                needed = sum(options_per_tree[i][0][1]
                             for i in range(tree_index + 1, tree_count))
                if leaves_used + leaf_count + needed > spec.leaf_budget:
                    continue
                chosen_structures[tree_index] = (root, leaf_count, mapping)
                outcome = structure_seed(tree_index + 1, leaves_used + leaf_count)
                if outcome is not None:
                    return outcome
            chosen_structures[tree_index] = None
            return None

        finals = structure_seed(0, 0)
        if finals is None:
            chosen_structures[:] = saved_structures
            accumulators[:] = saved_accumulators
            chosen_assignments[:] = saved_assignments
            return
        structures = tuple(chosen_structures)
        assignments = tuple(tuple(values) for values in chosen_assignments)
        error = sum(group_weight[g] * (finals[g] - group_original_mean[g]) ** 2
                    for g in range(group_count))
        best[0] = (error, assignments, structures, tuple(finals))
        chosen_structures[:] = saved_structures
        accumulators[:] = saved_accumulators
        chosen_assignments[:] = saved_assignments

    greedy_seed()
    structure_dfs(0, 0)
    if best[0] is None:
        raise DeploymentRejected('no compliant deployed model satisfies the device contract')

    error, assignments, structures, finals = best[0]
    deployed_trees = tuple(
        DeployedTree(index,
                     _assign_grid_leaves(root, assignments[index], spec.step),
                     assignments[index], spec.step)
        for index, (root, leaf_count, mapping) in enumerate(structures))
    deployed = DeployedModel(model.schema, spec, deployed_trees)
    return _result(deployed, stats, finals, error)


def _result(deployed, stats, finals, error):
    signatures = tuple(sorted(sig for sig, weight in stats.group_weight.items() if weight > 0))
    group_final = dict(zip(signatures, finals))
    cohort_means = {}
    for label, weight in stats.cohort_weight.items():
        if weight <= 0:
            continue
        mass = sum(stats.cohort_group_weight[(label, sig)] * group_final[sig]
                   for sig in signatures if (label, sig) in stats.cohort_group_weight)
        cohort_means[label] = mass / weight
    original_means = {
        label: stats.cohort_original_sum[label] / stats.cohort_weight[label]
        for label, weight in stats.cohort_weight.items() if weight > 0}
    return DeploymentResult(deployed, deployed.total_leaves, error,
                            cohort_means, original_means, stats.total_weight)
