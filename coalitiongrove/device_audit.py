"""Independent post-deployment reconciliation and mergeable audit summaries.

Each station replays its deployed model over its own calibration intake and
checks every received device report.  A report is quarantined, with a precise
reason and the first offending tree position, whenever identity, tree order,
leaf coverage, any intermediate accumulator score or the final score disagrees.
Only fully reconciled rows enter the mergeable statistics, so later cohort
means and whole-batch weighted squared differences are always computed over
verified evidence.
"""
from dataclasses import dataclass
from fractions import Fraction

from .calibration import (CalibrationBatch, CalibrationStats, build_stats,
                          signature_of_row)
from .device_report import DeviceReport


@dataclass(frozen=True)
class Quarantine:
    key: object
    reason: str
    first_bad_tree: object = None


@dataclass(frozen=True)
class ReconciledRow:
    key: str
    steps: tuple
    final: object
    original: object


@dataclass(frozen=True)
class ReconciledStats:
    features: tuple
    total_weight: object
    group_weight: dict
    group_device_sum: dict
    group_original_sum: dict
    cohort_weight: dict
    cohort_device_sum: dict
    cohort_original_sum: dict

    def merge(self, other):
        if self.features != other.features:
            raise ValueError('reconciled statistics use different feature orders')

        def add(first, second):
            result = dict(first)
            for key, value in second.items():
                result[key] = result.get(key, 0) + value
            return result

        return ReconciledStats(
            self.features,
            self.total_weight + other.total_weight,
            add(self.group_weight, other.group_weight),
            add(self.group_device_sum, other.group_device_sum),
            add(self.group_original_sum, other.group_original_sum),
            add(self.cohort_weight, other.cohort_weight),
            add(self.cohort_device_sum, other.cohort_device_sum),
            add(self.cohort_original_sum, other.cohort_original_sum))

    def cohort_device_means(self):
        return {label: self.cohort_device_sum[label] / self.cohort_weight[label]
                for label, weight in self.cohort_weight.items() if weight > 0}

    def cohort_original_means(self):
        return {label: self.cohort_original_sum[label] / self.cohort_weight[label]
                for label, weight in self.cohort_weight.items() if weight > 0}

    def weighted_squared_error(self):
        return sum(
            self.group_weight[sig] *
            (self.group_device_sum[sig] / self.group_weight[sig]
             - self.group_original_sum[sig] / self.group_weight[sig]) ** 2
            for sig in self.group_weight if self.group_weight[sig] > 0)

    def as_record(self):
        def encode(mapping):
            return {'-'.join(str(part) for part in key)
                    if isinstance(key, tuple) else key: str(value)
                    for key, value in mapping.items()}

        return {
            'features': self.features,
            'total_weight': str(self.total_weight),
            'group_weight': encode(self.group_weight),
            'group_device_sum': encode(self.group_device_sum),
            'group_original_sum': encode(self.group_original_sum),
            'cohort_weight': {key: str(value) for key, value in self.cohort_weight.items()},
            'cohort_device_sum': {key: str(value) for key, value in self.cohort_device_sum.items()},
            'cohort_original_sum': {key: str(value)
                                    for key, value in self.cohort_original_sum.items()},
        }

    @classmethod
    def from_record(cls, record):
        def decode_sig(mapping):
            return {tuple(int(part) for part in key.split('-')): Fraction(value)
                    for key, value in mapping.items()}

        def decode_plain(mapping):
            return {key: Fraction(value) for key, value in mapping.items()}

        return cls(
            tuple(record['features']),
            Fraction(record['total_weight']),
            decode_sig(record['group_weight']),
            decode_sig(record['group_device_sum']),
            decode_sig(record['group_original_sum']),
            decode_plain(record['cohort_weight']),
            decode_plain(record['cohort_device_sum']),
            decode_plain(record['cohort_original_sum']))


@dataclass(frozen=True)
class Reconciliation:
    reconciled: tuple
    quarantined: tuple
    stats: ReconciledStats
    base_stats: CalibrationStats

    @property
    def accepted_keys(self):
        return tuple(row.key for row in self.reconciled)

    @property
    def quarantine_reasons(self):
        return {item.key: (item.reason, item.first_bad_tree) for item in self.quarantined}

    def merge(self, other):
        return Reconciliation(
            self.reconciled + other.reconciled,
            self.quarantined + other.quarantined,
            self.stats.merge(other.stats),
            self.base_stats.merge(other.base_stats))


def _check_report_structure(model, report):
    expected = len(model.trees)
    if len(report.steps) != expected:
        if len(report.steps) < expected:
            return Quarantine(report.key, 'missing tree report', len(report.steps))
        return Quarantine(report.key, 'unexpected tree report', expected)
    seen = [step.tree_index for step in report.steps]
    if seen != list(range(expected)):
        for position, tree_index in enumerate(seen):
            if tree_index != position:
                return Quarantine(report.key, 'tree order mismatch', position)
    for position, step in enumerate(report.steps):
        if step.leaf_position < 0 or step.leaf_position >= model.trees[step.tree_index].leaf_count:
            return Quarantine(report.key, 'leaf position outside deployed tree', position)
    return None


def reconcile(model, original_model, batch, reports):
    """Replay the deployed model and isolate every report that cannot verify."""
    if not isinstance(batch, CalibrationBatch):
        raise TypeError('a CalibrationBatch is required')
    if model.schema.names != batch.schema.names:
        raise ValueError('deployed model schema and calibration batch disagree')
    if original_model.schema.names != batch.schema.names:
        raise ValueError('original model schema and calibration batch disagree')

    intake = {row.key: row for row in batch.rows}
    seen_keys = set()
    reconciled = []
    quarantined = []
    group_weight, group_device_sum, group_original_sum = {}, {}, {}
    cohort_weight, cohort_device_sum, cohort_original_sum = {}, {}, {}

    for report in reports:
        if not isinstance(report, DeviceReport):
            quarantined.append(Quarantine(None, 'malformed report is not a DeviceReport'))
            continue
        if report.key not in intake:
            quarantined.append(Quarantine(report.key, 'sample identity not in local intake'))
            continue
        if report.key in seen_keys:
            quarantined.append(Quarantine(report.key, 'duplicate sample identity'))
            continue
        structural = _check_report_structure(model, report)
        if structural is not None:
            quarantined.append(structural)
            continue
        row = intake[report.key]
        trace_result = model.trace_normalized(row.values)
        failure = None
        for position, (actual, reported) in enumerate(
                zip(trace_result.steps, report.steps, strict=True)):
            if reported.leaf_position != actual.leaf_position:
                failure = Quarantine(report.key, 'leaf position mismatch', position)
                break
            if reported.coefficient != actual.coefficient:
                failure = Quarantine(report.key, 'grid coefficient mismatch', position)
                break
            if reported.added != actual.added:
                failure = Quarantine(report.key, 'added leaf value mismatch', position)
                break
            if reported.score != actual.score:
                failure = Quarantine(report.key, 'intermediate accumulator score mismatch',
                                     position)
                break
        if failure is None and report.final != trace_result.final:
            failure = Quarantine(report.key, 'final score mismatch', len(model.trees) - 1)
        if failure is not None:
            quarantined.append(failure)
            continue

        seen_keys.add(report.key)
        original = original_model.predict_normalized(row.values)
        reconciled.append(ReconciledRow(
            report.key, tuple(trace_result.steps), trace_result.final, original))
        if row.weight <= 0:
            continue
        signature = signature_of_row(original_model, row.values)
        group_weight[signature] = group_weight.get(signature, 0) + row.weight
        group_device_sum[signature] = group_device_sum.get(signature, 0) + row.weight * trace_result.final
        group_original_sum[signature] = group_original_sum.get(signature, 0) + row.weight * original
        for label in row.cohorts:
            cohort_weight[label] = cohort_weight.get(label, 0) + row.weight
            cohort_device_sum[label] = cohort_device_sum.get(label, 0) + row.weight * trace_result.final
            cohort_original_sum[label] = cohort_original_sum.get(label, 0) + row.weight * original

    reconciled_weight = sum(group_weight.values())
    stats = ReconciledStats(
        batch.schema.names, reconciled_weight, group_weight, group_device_sum,
        group_original_sum, cohort_weight, cohort_device_sum, cohort_original_sum)
    return Reconciliation(tuple(reconciled), tuple(quarantined), stats,
                          build_stats(original_model, batch))
