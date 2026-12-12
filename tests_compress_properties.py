"""Exact-property checks for compressed device deployment (not shipped as a demo)."""
import sys
from fractions import Fraction
from itertools import product

sys.path.insert(0, '/workspace')

from coalitiongrove import (CalibrationRow, DeviceConvention, Ensemble, Leaf,
                            Refusal, Schema, Split)
from coalitiongrove.calibration import (StationCalibration,
                                        build_station_calibration,
                                        merge_calibrations, merged_digest,
                                        routing_signature)
from coalitiongrove.compress import device_score_trace, fit_compressed
from coalitiongrove.prune import (DeployedModel, DeviceSplit, device_route,
                                  enumerate_prunings, materialize,
                                  structure_options)
from coalitiongrove.review import (OperationalRow, merge_reviews, reconcile,
                                   review_station)


def model_and_rows():
    schema = Schema(('x', 'z'))
    root_a = Split(0, 0, Leaf(1), Split(1, 0, Leaf(4), Leaf(10)))
    root_b = Split(0, 5, Leaf(-1), Leaf(3), missing_left=False)
    ensemble = Ensemble(schema, ((1, root_a), (1, root_b)), 0)
    convention = DeviceConvention(
        start=Fraction(1, 2), leaf_grid=(-2, -1, 0, 1, 2, 3, 4, 5, 10),
        lower=-3, upper=12)
    east = [
        CalibrationRow('e1', (0, None), 2, ('west-overlap',)),
        CalibrationRow('e2', (1, 1), 3, ('vanguard', 'west-overlap')),
        CalibrationRow('e3', (1, 0), 1, ()),
    ]
    west = [
        CalibrationRow('w1', (6, 6), 4, ('vanguard',)),
        CalibrationRow('w2', (0, -2), 2, ('west-overlap',)),
        CalibrationRow('w3', (1, 1), 1, ('vanguard', 'west-overlap',)),
    ]
    return schema, ensemble, convention, east, west


def test_pruning_preserves_surviving_routing():
    _schema, ensemble, _conv, _e, _w = model_and_rows()
    root = ensemble.trees[0][1]
    originals = {id(node): (node.feature, node.threshold, node.missing_left)
                 for node in _walk(root) if isinstance(node, Split)}
    for skeleton in enumerate_prunings(root, 3):
        tree = materialize(skeleton, root)
        for node in _walk_device(tree.root):
            if isinstance(node, DeviceSplit):
                original = originals_by_index(root)[node.original_index]
                assert (node.feature, node.threshold, node.missing_left) == original
        # Coverage partitions the original leaf set once.
        covered = [i for leaf in tree.leaves for i in leaf.covered]
        assert sorted(covered) == list(range(3)) and len(covered) == len(set(covered))
    print('ok surviving splits keep threshold/missing routing and coverage partitions')


def _walk(root):
    out, todo = [], [root]
    while todo:
        node = todo.pop()
        out.append(node)
        if isinstance(node, Split):
            todo.extend((node.right, node.left))
    return out


def _walk_device(root):
    from coalitiongrove.prune import DeviceLeaf
    out, todo = [], [root]
    while todo:
        node = todo.pop()
        out.append(node)
        if isinstance(node, DeviceSplit):
            todo.extend((node.right, node.left))
    return out


def originals_by_index(root):
    from coalitiongrove.prune import _original_indices
    indices = _original_indices(root)
    return {indices[id(node)]: (node.feature, node.threshold, node.missing_left)
            for node in _walk(root) if isinstance(node, Split)}


def test_exhaustive_global_optimum():
    _schema, ensemble, convention, east, west = model_and_rows()
    reports = [build_station_calibration('east', ensemble, convention, east, 'm'),
               build_station_calibration('west', ensemble, convention, west, 'm')]
    merged = merge_calibrations(reports)
    result = fit_compressed(ensemble, convention, merged, 4, merged_digest(reports))
    assert not isinstance(result, Refusal)

    # Independently enumerate every structure x grid assignment and confirm no
    # compliant candidate beats the fitter's WSE.
    signatures = tuple(sorted(merged.signature_mass))
    grid = convention.leaf_grid
    best = None
    compliant = 0
    for structure in structure_options(ensemble.trees, 4):
        trees = tuple(materialize(sk, root)
                      for sk, (_, root) in zip(structure, ensemble.trees))
        reached = [sorted({_leaf_at(trees, t, s) for s in signatures})
                   for t in range(len(trees))]
        for choices in product(range(len(grid)), repeat=sum(map(len, reached))):
            levels, cursor = [], 0
            for tree, hits in zip(trees, reached):
                local = [grid[0]] * tree.leaf_count
                for leaf in hits:
                    local[leaf] = grid[choices[cursor]]
                    cursor += 1
                levels.append(tuple(local))
            tracks = _tracks(convention, trees, signatures, tuple(levels))
            if not _groups_feasible(merged, tracks, signatures):
                continue
            compliant += 1
            wse = sum(merged.signature_mass[s].weight
                      * (tracks[s] - merged.signature_mass[s].weighted_score
                         / merged.signature_mass[s].weight) ** 2
                      for s in signatures)
            best = wse if best is None or wse < best else best
    assert compliant == result.compliant_candidates
    assert best == result.weighted_squared_error
    print('ok global optimum confirmed by independent exhaustive enumeration:',
          result.weighted_squared_error)


def _leaf_at(trees, tree_index, signature):
    tree = trees[tree_index]
    original_leaf = signature[tree_index]
    for index, covered in enumerate(tree.coverage):
        if original_leaf in covered:
            return index
    raise AssertionError


def _tracks(convention, trees, signatures, levels):
    tracks = {}
    for signature in signatures:
        acc = convention.start
        for t, tree in enumerate(trees):
            leaf = _leaf_at(trees, t, signature)
            acc = convention.clip(acc + levels[t][leaf])
        tracks[signature] = acc
    return tracks


def _groups_feasible(merged, tracks, signatures):
    for name, mass in merged.group_mass.items():
        if mass.weight <= 0:
            continue
        cells = merged.group_signature_mass[name]
        total = sum(cells[s].weight for s in signatures if s in cells)
        device = sum(cells[s].weight * tracks[s]
                     for s in signatures if s in cells)
        if device != mass.weighted_score:
            return False
    return True


def test_refusal_when_budget_too_tight():
    _schema, ensemble, convention, east, west = model_and_rows()
    merged = merge_calibrations((
        build_station_calibration('east', ensemble, convention, east, 'm'),
        build_station_calibration('west', ensemble, convention, west, 'm')))
    result = fit_compressed(ensemble, convention, merged, 2, 'c')
    assert isinstance(result, Refusal) and result.grid_assignments_evaluated > 0
    print('ok tight leaf budget refuses deployment explicitly')


def test_wire_roundtrip_and_digest_binding():
    _schema, ensemble, convention, east, west = model_and_rows()
    report = build_station_calibration('east', ensemble, convention, east, 'm')
    decoded = StationCalibration.from_record(report.as_record())
    assert decoded.as_record() == report.as_record()
    assert decoded.convention_digest == convention.digest
    other_convention = DeviceConvention(0, (0, 1), -1, 1)
    other = build_station_calibration('east', ensemble, other_convention, east, 'm')
    try:
        merge_calibrations((report, other))
    except ValueError:
        pass
    else:
        raise AssertionError('convention mismatch must fail merging')
    print('ok calibration wire roundtrip and convention digest binding')


def test_deterministic_batching_and_audit_steps():
    _schema, ensemble, convention, east, west = model_and_rows()
    merged = merge_calibrations((
        build_station_calibration('east', ensemble, convention, east, 'm'),
        build_station_calibration('west', ensemble, convention, west, 'm')))
    result = fit_compressed(ensemble, convention, merged, 4, 'c')
    model = result.model
    rows = east + west
    scores = [device_score_trace(ensemble, convention, model,
                                 ensemble.schema.normalize(r.values)) for r in rows]
    for permutation in (list(reversed(rows)), rows[1:] + rows[:1]):
        permuted = [device_score_trace(ensemble, convention, model,
                                       ensemble.schema.normalize(r.values))
                    for r in permutation]
        lookup = {r.sample_id: s for r, s in zip(rows, scores)}
        assert all(lookup[r.sample_id] == s for r, s in zip(permutation, permuted))

    # Tree-order corruption must be caught when intermediate scores differ.
    row = next(r for r in rows
               if len({device_score_trace(ensemble, convention, model,
                                          ensemble.schema.normalize(r.values))[1],
                       device_score_trace(ensemble, convention, model,
                                          ensemble.schema.normalize(r.values))[2]}) == 2)
    values = ensemble.schema.normalize(row.values)
    good_steps = device_score_trace(ensemble, convention, model, values)
    leaves = tuple(device_route(tree, values) for tree in model.trees)
    swapped = list(good_steps)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    summary = review_station(
        'west', ensemble, convention, model, [row],
        [OperationalRow(row.sample_id, tuple(swapped), leaves)])
    # Swapping the post-tree scores first corrupts tree 0's reported accumulation.
    assert len(summary.failures) == 1 and summary.failures[0].first_bad_tree == 0
    print('ok batching is deterministic and tree-order drift fails per-tree audit')


def test_reconciliation_masses_merge():
    _schema, ensemble, convention, east, west = model_and_rows()
    reports = [build_station_calibration('east', ensemble, convention, east, 'm'),
               build_station_calibration('west', ensemble, convention, west, 'm')]
    merged = merge_calibrations(reports)
    result = fit_compressed(ensemble, convention, merged, 4, merged_digest(reports))
    model = result.model

    def clean(rows, station):
        report = []
        for row in rows:
            values = ensemble.schema.normalize(row.values)
            report.append(OperationalRow(
                row.sample_id,
                device_score_trace(ensemble, convention, model, values),
                tuple(device_route(tree, values) for tree in model.trees)))
        return review_station(station, ensemble, convention, model, rows, report)

    pooled = merge_reviews((clean(east, 'east'), clean(west, 'west')))
    reconciliation = reconcile(pooled, merged.group_mass)
    assert reconciliation.all_means_match
    assert reconciliation.weighted_squared_error == result.weighted_squared_error
    assert pooled.verified_row_count == len(east) + len(west)
    print('ok merged review reconciles every group mean and the fit WSE')


def test_deployed_model_wire_roundtrip():
    _schema, ensemble, convention, east, west = model_and_rows()
    merged = merge_calibrations((
        build_station_calibration('east', ensemble, convention, east, 'm'),
        build_station_calibration('west', ensemble, convention, west, 'm')))
    model = fit_compressed(ensemble, convention, merged, 4, 'c').model
    restored = DeployedModel.from_record(model.as_record())
    assert restored.as_record() == model.as_record()
    assert restored.digest == model.digest
    for row in east + west:
        values = ensemble.schema.normalize(row.values)
        assert device_score_trace(ensemble, convention, restored, values) \
            == device_score_trace(ensemble, convention, model, values)
    print('ok deployed model survives canonical wire roundtrip')


def test_per_tree_clipping_is_modeled():
    schema = Schema(('x',))
    root = Split(0, 0, Leaf(5), Leaf(0))
    ensemble = Ensemble(schema, ((1, root), (1, root)), 0)
    full = structure_options(ensemble.trees, 4)[-1]
    trees = tuple(materialize(sk, part[1]) for sk, part in zip(full, ensemble.trees))
    upper = DeviceConvention(0, (0, 5), 0, 6)
    high = DeployedModel(upper.digest, trees,
                         ((Fraction(5), Fraction(5)), (Fraction(5), Fraction(5))),
                         full, ((1, 1), (1, 1)))
    assert device_score_trace(ensemble, upper, high, (0,)) == (0, 5, 6)
    lower = DeviceConvention(0, (-5, 0), -6, 6)
    low = DeployedModel(lower.digest, trees,
                        ((Fraction(-5), Fraction(-5)), (Fraction(-5), Fraction(-5))),
                        full, ((0, 0), (0, 0)))
    assert device_score_trace(ensemble, lower, low, (0,)) == (0, -5, -6)
    print('ok inclusive clipping is applied after every tree')


if __name__ == '__main__':
    test_pruning_preserves_surviving_routing()
    test_exhaustive_global_optimum()
    test_refusal_when_budget_too_tight()
    test_wire_roundtrip_and_digest_binding()
    test_deployed_model_wire_roundtrip()
    test_deterministic_batching_and_audit_steps()
    test_reconciliation_masses_merge()
    test_per_tree_clipping_is_modeled()
    print('all compression property checks passed')
