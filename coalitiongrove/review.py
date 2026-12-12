"""Post-deployment review with per-tree reconciliation and mergeable summaries.

Each station independently holds the deployed model, the device convention,
its own original calibration rows and the operational report carrying sample
identity plus the device score after every accumulation. A correct final score
is not enough: the verifier also checks tree order, reached coverage and every
intermediate score. The first differing tree position (or a missing item) is
reported per sample. Reports with missing, duplicate or identity-mismatched
entries are quarantined and never enter a verified summary.
"""
from dataclasses import dataclass
from fractions import Fraction

from .prune import device_route
from .compress import device_score_trace
from .calibration import Mass, original_score, routing_signature


@dataclass(frozen=True)
class OperationalRow:
    sample_id: str
    step_scores: tuple
    leaf_indices: tuple


@dataclass(frozen=True)
class ReviewFailure:
    sample_id: str
    first_bad_tree: object
    reason: str


@dataclass(frozen=True)
class ReviewSummary:
    """Additive verified masses; quarantined or failed rows are excluded."""

    station: str
    model_digest: str
    convention_digest: str
    expected_row_count: int
    verified_row_count: int
    quarantined: tuple
    failures: tuple
    global_mass: Mass
    group_mass: dict
    group_signature_mass: dict
    wse_mass: Fraction

    def as_record(self):
        return {
            'station': self.station,
            'model_digest': self.model_digest,
            'convention_digest': self.convention_digest,
            'expected_row_count': self.expected_row_count,
            'verified_row_count': self.verified_row_count,
            'quarantined': list(self.quarantined),
            'failures': [{'sample_id': item.sample_id,
                          'first_bad_tree': item.first_bad_tree,
                          'reason': item.reason} for item in self.failures],
            'global_mass': {'weight': str(self.global_mass.weight),
                            'weighted_score': str(self.global_mass.weighted_score)},
            'group_mass': {
                name: {'weight': str(mass.weight),
                       'weighted_score': str(mass.weighted_score)}
                for name, mass in sorted(self.group_mass.items())},
            'group_signature_mass': {
                name: [
                    {'signature': list(signature),
                     'weight': str(mass.weight),
                     'weighted_score': str(mass.weighted_score)}
                    for signature, mass in sorted(entries.items())
                ]
                for name, entries in sorted(self.group_signature_mass.items())},
            'wse_mass': str(self.wse_mass),
        }

    @classmethod
    def from_record(cls, record):
        def mass(entry):
            return Mass(Fraction(entry['weight']), Fraction(entry['weighted_score']))

        return cls(
            record['station'], record['model_digest'], record['convention_digest'],
            int(record['expected_row_count']), int(record['verified_row_count']),
            tuple(record['quarantined']),
            tuple(ReviewFailure(item['sample_id'], item['first_bad_tree'], item['reason'])
                  for item in record['failures']),
            mass(record['global_mass']),
            {name: mass(entry) for name, entry in record['group_mass'].items()},
            {name: {tuple(entry['signature']): mass(entry)
                    for entry in entries}
             for name, entries in record['group_signature_mass'].items()},
            Fraction(record['wse_mass']))


def _intake(rows, report):
    """Reject missing, duplicate or identity-mismatched operational results."""
    by_id = {}
    duplicates = set()
    for item in report:
        if item.sample_id in by_id:
            duplicates.add(item.sample_id)
        by_id[item.sample_id] = item
    local_ids = {row.sample_id for row in rows}
    missing = tuple(sorted(local_ids - set(by_id)))
    unknown = tuple(sorted(set(by_id) - local_ids))
    quarantined = tuple(sorted(duplicates.union(missing).union(unknown)))
    clean = []
    for row in rows:
        item = by_id.get(row.sample_id)
        if item is None or row.sample_id in duplicates:
            continue
        clean.append((row, item))
    return clean, quarantined


def review_station(station, ensemble, convention, model, rows, report):
    """Independently verify every step and emit only mergeable verified masses."""
    if model.convention_digest != convention.digest:
        raise ValueError('model was not fitted for this device convention')
    tree_count = len(ensemble.trees)
    clean, quarantined = _intake(rows, report)
    failures = []
    global_mass = Mass()
    group_mass, group_signature_mass = {}, {}
    wse_mass = Fraction(0)
    verified = 0

    for row, item in clean:
        values = ensemble.schema.normalize(row.values)
        expected_steps = device_score_trace(ensemble, convention, model, values)
        expected_leaves = tuple(device_route(tree, values) for tree in model.trees)
        first_bad, reason = None, ''
        if len(item.step_scores) != tree_count + 1:
            reason = 'missing step score'
        elif item.step_scores[0] != convention.start:
            first_bad, reason = 0, 'public start mismatch'
        elif len(item.leaf_indices) != tree_count:
            reason = 'missing leaf coverage'
        else:
            for tree_index in range(tree_count):
                reported_leaf = item.leaf_indices[tree_index]
                if not isinstance(reported_leaf, int) \
                        or not 0 <= reported_leaf < model.trees[tree_index].leaf_count:
                    first_bad, reason = tree_index, 'coverage index out of range'
                    break
                if reported_leaf != expected_leaves[tree_index]:
                    first_bad, reason = tree_index, 'coverage mismatch'
                    break
                if item.step_scores[tree_index + 1] != expected_steps[tree_index + 1]:
                    first_bad, reason = tree_index, 'intermediate score mismatch'
                    break
        if first_bad is not None or reason:
            failures.append(ReviewFailure(row.sample_id, first_bad, reason))
            continue

        verified += 1
        if row.weight <= 0:
            continue
        original = original_score(ensemble, values)
        final = expected_steps[-1]
        signature = routing_signature(ensemble, values)
        global_mass.weight += row.weight
        global_mass.weighted_score += row.weight * final
        wse_mass += row.weight * (final - original) ** 2
        for name in row.groups:
            group = group_mass.setdefault(name, Mass())
            group.weight += row.weight
            group.weighted_score += row.weight * final
            cells = group_signature_mass.setdefault(name, {})
            cell = cells.setdefault(signature, Mass())
            cell.weight += row.weight
            cell.weighted_score += row.weight * final

    return ReviewSummary(
        station, model.digest, convention.digest, len(rows), verified,
        quarantined, tuple(failures), global_mass, group_mass,
        group_signature_mass, wse_mass)


def merge_reviews(summaries):
    """Pool verified review summaries, rejecting incompatible or duplicate feeds."""
    if not summaries:
        raise ValueError('at least one review summary is required')
    first = summaries[0]
    stations = set()
    global_mass = Mass()
    group_mass, group_signature_mass = {}, {}
    wse_mass = Fraction(0)
    expected, verified = 0, 0
    quarantined, failures = [], []
    for summary in summaries:
        if summary.model_digest != first.model_digest:
            raise ValueError('review summaries reference different deployed models')
        if summary.convention_digest != first.convention_digest:
            raise ValueError('review summaries reference different conventions')
        if summary.station in stations:
            raise ValueError(f'duplicate review summary for {summary.station}')
        stations.add(summary.station)
        expected += summary.expected_row_count
        verified += summary.verified_row_count
        quarantined.extend(summary.quarantined)
        failures.extend(summary.failures)
        global_mass.weight += summary.global_mass.weight
        global_mass.weighted_score += summary.global_mass.weighted_score
        wse_mass += summary.wse_mass
        for name, mass in summary.group_mass.items():
            merged = group_mass.setdefault(name, Mass())
            merged.weight += mass.weight
            merged.weighted_score += mass.weighted_score
        for name, entries in summary.group_signature_mass.items():
            target = group_signature_mass.setdefault(name, {})
            for signature, mass in entries.items():
                merged = target.setdefault(signature, Mass())
                merged.weight += mass.weight
                merged.weighted_score += mass.weighted_score
    return ReviewSummary(
        'merged', first.model_digest, first.convention_digest, expected, verified,
        tuple(sorted(quarantined)), tuple(failures), global_mass, group_mass,
        group_signature_mass, wse_mass)


@dataclass(frozen=True)
class Reconciliation:
    verified_rows: int
    expected_rows: int
    quarantined: tuple
    failures: tuple
    weighted_squared_error: object
    group_device_means: dict
    group_original_means: dict
    all_means_match: bool


def reconcile(merged_review, original_groups):
    """Recheck population means and full-batch WSE over the verified subset."""
    device_means, original_means = {}, {}
    for name, mass in merged_review.group_mass.items():
        if mass.weight > 0:
            device_means[name] = mass.weighted_score / mass.weight
    for name, mass in original_groups.items():
        if mass.weight > 0:
            original_means[name] = mass.weighted_score / mass.weight
    all_match = all(
        name in device_means and device_means[name] == original_means[name]
        for name in original_means)
    return Reconciliation(
        merged_review.verified_row_count, merged_review.expected_row_count,
        merged_review.quarantined, merged_review.failures,
        merged_review.wse_mass, device_means, original_means, all_match)
