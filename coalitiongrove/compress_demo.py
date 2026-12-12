"""End-to-end compressed deployment demo: private calibration, fit and review."""
from fractions import Fraction
import sys

from . import Ensemble, Leaf, Schema, Split
from .calibration import (CalibrationRow, StationCalibration,
                          build_station_calibration, merge_calibrations,
                          merged_digest)
from .compress import Refusal, device_score_trace, fit_compressed
from .device import DeviceConvention
from .prune import device_route, signature_device_leaves
from .review import OperationalRow, merge_reviews, reconcile, review_station


def _model():
    schema = Schema(('x', 'z'))
    root_a = Split(0, 0, Leaf(1), Split(1, 0, Leaf(4), Leaf(10)))
    root_b = Split(0, 5, Leaf(-1), Leaf(3), missing_left=False)
    return Ensemble(schema, ((1, root_a), (1, root_b)), offset=0)


def _convention():
    return DeviceConvention(start=0, leaf_grid=(-2, -1, 0, 1, 2, 3, 4, 5, 10),
                            lower=-3, upper=12)


def _rows():
    east = [
        CalibrationRow('e1', (0, None), 2, ('west-overlap',)),
        CalibrationRow('e2', (1, 1), 3, ('vanguard', 'west-overlap')),
        CalibrationRow('e3', (1, 0), 1, ()),
    ]
    west = [
        CalibrationRow('w1', (6, 6), 4, ('vanguard',)),
        CalibrationRow('w2', (0, -2), 2, ('west-overlap',)),
        CalibrationRow('w3', (1, 1), 1, ('vanguard', 'west-overlap')),
    ]
    return east, west


def _signature_final_scores(ensemble, convention, model, merged):
    device_trees = model.trees
    signature_leaves = signature_device_leaves(
        device_trees, tuple(merged.signature_mass))
    scores = {}
    for signature, leaves in signature_leaves.items():
        accumulator = convention.start
        for leaf_index, levels in zip(leaves, model.values):
            accumulator = convention.clip(accumulator + levels[leaf_index])
        scores[signature] = accumulator
    return scores


def _operational_report(ensemble, convention, model, rows, corrupt=None):
    report = []
    corrupt = corrupt or {}
    for row in rows:
        values = ensemble.schema.normalize(row.values)
        steps = list(device_score_trace(ensemble, convention, model, values))
        leaves = [device_route(tree, values) for tree in model.trees]
        kind = corrupt.get(row.sample_id)
        if kind == 'step':
            steps[2] += Fraction(1)
        elif kind == 'coverage':
            leaves[1] = 1 - leaves[1]
        elif kind == 'order':
            steps[1], steps[2] = steps[2], steps[1]
        report.append(OperationalRow(row.sample_id, tuple(steps), tuple(leaves)))
    return report


def _calibration(ensemble, convention, east_rows, west_rows):
    east = build_station_calibration(
        'east', ensemble, convention, east_rows, 'original-model-v1')
    west = build_station_calibration(
        'west', ensemble, convention, west_rows, 'original-model-v1')
    # Records cross the boundary; the fitter side only sees the decoded aggregates.
    east = StationCalibration.from_record(east.as_record())
    west = StationCalibration.from_record(west.as_record())
    merged = merge_calibrations((east, west))
    return merged, merged_digest((east, west))


def run(name):
    ensemble = _model()
    convention = _convention()
    east_rows, west_rows = _rows()
    merged, calibration_id = _calibration(ensemble, convention, east_rows, west_rows)

    if name == 'fit':
        result = fit_compressed(ensemble, convention, merged, leaf_budget=4,
                                calibration_digest=calibration_id)
        assert not isinstance(result, Refusal)
        model = result.model
        assert model.total_leaves <= 4

        final_scores = _signature_final_scores(ensemble, convention, model, merged)
        # Every positive-weight named population, including overlapping ones,
        # restores the original weighted mean exactly under clipping.
        for group, original_mean in result.population_means.items():
            mass = merged.group_mass[group]
            assert mass.weight > 0
            device_mass = sum(
                cell.weight * final_scores[signature]
                for signature, cell in merged.group_signature_mass[group].items())
            assert device_mass == original_mean * mass.weight

        # The deployed model is deterministic: batching never changes a row score.
        all_rows = east_rows + west_rows
        reference = {
            row.sample_id: device_score_trace(
                ensemble, convention, model, ensemble.schema.normalize(row.values))
            for row in all_rows}
        for batch in (east_rows, west_rows, list(reversed(all_rows)), all_rows):
            for row in batch:
                assert device_score_trace(
                    ensemble, convention, model,
                    ensemble.schema.normalize(row.values)) == reference[row.sample_id]

        print('== exact compressed fit ==')
        print('model digest:', model.digest)
        print('total leaves:', model.total_leaves,
              'structures:', result.candidate_structures,
              'compliant candidates:', result.compliant_candidates,
              'grid assignments:', result.grid_assignments_evaluated)
        print('weighted squared error:', result.weighted_squared_error)
        print('population means:',
              {k: str(v) for k, v in result.population_means.items()})
        return result

    if name == 'refuse':
        tight = DeviceConvention(start=0, leaf_grid=(0,), lower=-1, upper=1)
        east = build_station_calibration(
            'east', ensemble, tight, east_rows, 'original-model-v1')
        west = build_station_calibration(
            'west', ensemble, tight, west_rows, 'original-model-v1')
        merged_tight = merge_calibrations((east, west))
        result = fit_compressed(
            ensemble, tight, merged_tight, leaf_budget=2,
            calibration_digest='tight-calibration')
        assert isinstance(result, Refusal)
        print('== deployment refused ==')
        print('reasons:', result.reasons)
        print('structures evaluated:', result.candidate_structures,
              'grid assignments:', result.grid_assignments_evaluated)
        return result

    if name == 'review':
        result = fit_compressed(ensemble, convention, merged, leaf_budget=4,
                                calibration_digest=calibration_id)
        model = result.model

        good = _operational_report(ensemble, convention, model, east_rows)
        east_summary = review_station(
            'east', ensemble, convention, model, east_rows, good)
        assert not east_summary.failures and not east_summary.quarantined

        corrupt_report = _operational_report(
            ensemble, convention, model, west_rows,
            corrupt={'w2': 'step', 'w1': 'coverage'})
        west_summary = review_station(
            'west', ensemble, convention, model, west_rows, corrupt_report)
        assert {failure.sample_id for failure in west_summary.failures} == {'w1', 'w2'}
        first_bad = {failure.sample_id: failure.first_bad_tree
                     for failure in west_summary.failures}
        assert first_bad['w2'] == 1 and first_bad['w1'] == 1

        # Duplicate and unknown identities are quarantined, never merged.
        duplicated = list(corrupt_report) + [corrupt_report[0]]
        duplicated.append(OperationalRow('ghost', (0, 0, 0), (0, 0)))
        quarantined_summary = review_station(
            'west', ensemble, convention, model, west_rows, duplicated)
        assert 'ghost' in quarantined_summary.quarantined
        assert 'w1' in quarantined_summary.quarantined

        pooled = merge_reviews((east_summary, west_summary))
        reconciliation = reconcile(pooled, merged.group_mass)
        assert reconciliation.verified_rows == east_summary.verified_row_count + 1
        # With every operational row verified, all population means reconcile.
        clean_west = review_station(
            'west', ensemble, convention, model, west_rows,
            _operational_report(ensemble, convention, model, west_rows))
        clean_pool = merge_reviews((east_summary, clean_west))
        clean_reconciliation = reconcile(clean_pool, merged.group_mass)
        assert clean_reconciliation.all_means_match
        assert clean_reconciliation.weighted_squared_error == result.weighted_squared_error
        print('== per-tree station review ==')
        print('west failures:', [(f.sample_id, f.first_bad_tree, f.reason)
                                 for f in west_summary.failures])
        print('quarantined identities:', quarantined_summary.quarantined)
        print('verified rows after merge:', reconciliation.verified_rows,
              'of', reconciliation.expected_rows)
        print('corrupted-review WSE (failed rows excluded):',
              reconciliation.weighted_squared_error)
        print('clean-review WSE equals fit WSE:',
              clean_reconciliation.weighted_squared_error == result.weighted_squared_error)
        print('device means:',
              {k: str(v) for k, v in clean_reconciliation.group_device_means.items()})
        print('all group means match on the clean review:',
              clean_reconciliation.all_means_match)
        return reconciliation

    raise ValueError(f'unknown workflow {name}')


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ('fit', 'refuse', 'review'):
        print('usage: python3 -m coalitiongrove.compress_demo fit|refuse|review')
        raise SystemExit(2)
    run(sys.argv[1])


if __name__ == '__main__':
    main()
