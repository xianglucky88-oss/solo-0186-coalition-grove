"""Pool scheduled permit reports into one exact conditional delivery."""
from dataclasses import dataclass
from fractions import Fraction

from .permit_report import parse_permit
from .shard_report import Estimate


class DispatchFault(ValueError):
    """The dispatch cannot be delivered; each fault category is listed separately."""

    def __init__(self, conflicts=(), missing=(), over_quota=(), misattributed=()):
        self.conflicts = tuple(conflicts)
        self.missing = tuple(missing)
        self.over_quota = tuple(over_quota)
        self.misattributed = tuple(misattributed)
        parts = []
        if self.conflicts:
            parts.append(f'conflicting receipts: {list(self.conflicts)}')
        if self.missing:
            parts.append(f'missing reports: {list(self.missing)}')
        if self.over_quota:
            parts.append(f'over quota: {list(self.over_quota)}')
        if self.misattributed:
            parts.append(f'misattributed permits: {list(self.misattributed)}')
        super().__init__('; '.join(parts) or 'dispatch fault')


@dataclass(frozen=True)
class PooledDelivery:
    batch: str
    total_weight: Fraction
    estimates: tuple
    permits: tuple


def _valid_estimates(dispatch, report, size):
    """Drop filler slots and check the real queries in their published order."""
    real = set(dispatch.queries)
    estimates = tuple(row for row in report.estimates if row.key in real)
    if tuple(row.key for row in estimates) != dispatch.queries:
        raise ValueError(f'query order mismatch for {report.station}')
    responsible = dispatch.query_station
    for row in estimates:
        if len(row.support_mass) != size or len(row.score_mass) != size:
            raise ValueError(f'coalition width mismatch for {report.station}')
        if any(mass < 0 for mass in row.support_mass):
            raise ValueError(f'negative support mass for {report.station}')
        if row.support_mass[0] != report.weight:
            raise ValueError(f'cohort weight disagrees with the empty coalition for {report.station}')
        if (row.prediction is not None) != (responsible[row.key] == report.station):
            raise ValueError(f'prediction responsibility mismatch for {report.station}')
    return estimates


def pool_scheduled(dispatch, reports):
    """Deliver exact results over the effective background of all stations.

    Raw support and score masses pool across cohorts, so differing conditional
    exposure no longer blocks the dispatch. Reports from a re-issued epoch are
    void, identical duplicates have no new effect, and filler slots never enter
    scoring. Conflicting receipts, missing reports, over-quota permits and
    misattributed permits are reported separately via DispatchFault.
    """
    size = 1 << len(dispatch.features)
    epochs, quota = dispatch.station_epoch, dispatch.station_quota
    seen, faulted = {}, {}
    for report in reports:
        if report.batch != dispatch.batch or report.station not in epochs:
            raise ValueError('report does not belong to this dispatch')
        station = report.station
        if report.epoch != epochs[station]:
            continue  # a re-issued epoch voids the old report
        if station in faulted or station in seen:
            if station in seen and seen[station][0] != report:
                faulted[station] = 'conflicts'
                del seen[station]
            continue  # identical duplicates have no new effect
        if report.features != dispatch.features:
            raise ValueError(f'feature order mismatch for {station}')
        serials = []
        for permit in report.permits:
            owner, epoch, serial = parse_permit(permit)
            if owner != station or epoch != report.epoch:
                faulted[station] = 'misattributed'
                break
            serials.append(serial)
        if station in faulted:
            continue  # permits of another station or epoch never enter the delivery
        if len(set(serials)) != len(serials):
            raise ValueError(f'duplicate permit serial for {station}')
        if len(serials) > quota[station] or any(serial > quota[station] for serial in serials):
            faulted[station] = 'over_quota'
            continue
        seen[station] = (report, _valid_estimates(dispatch, report, size))
    missing = tuple(station for station in dispatch.stations
                    if station not in seen and station not in faulted)
    if faulted or missing:
        raise DispatchFault(
            conflicts=tuple(s for s in dispatch.stations if faulted.get(s) == 'conflicts'),
            missing=missing,
            over_quota=tuple(s for s in dispatch.stations if faulted.get(s) == 'over_quota'),
            misattributed=tuple(s for s in dispatch.stations if faulted.get(s) == 'misattributed'))
    ordered = tuple(seen[station] for station in dispatch.stations)
    weights = tuple(report.weight for report, _ in ordered)
    if any(weight <= 0 for weight in weights):
        raise ValueError('station weight must be positive')
    total = sum(weights)
    estimates = []
    for position, key in enumerate(dispatch.queries):
        rows = tuple(estimates[position] for _, estimates in ordered)
        support_mass = tuple(sum(row.support_mass[mask] for row in rows) for mask in range(size))
        score_mass = tuple(sum(row.score_mass[mask] for row in rows) for mask in range(size))
        prediction = next(row.prediction for row in rows if row.prediction is not None)
        values = tuple(score / mass if mass else None
                       for mass, score in zip(support_mass, score_mass))
        if not support_mass[-1]:
            values = (*values[:-1], prediction)
        estimates.append(Estimate(key, prediction, values,
                                  tuple(mass / total for mass in support_mass)))
    permits = tuple((station, seen[station][0].permits) for station in dispatch.stations)
    return PooledDelivery(dispatch.batch, total, tuple(estimates), permits)
