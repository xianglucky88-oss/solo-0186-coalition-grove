"""One-round private calibration summaries that never leave a station.

A station sees the original ensemble, the public device convention and its own
weighted calibration rows. It never sends a row, feature vector or population
membership table. It sends only additive masses keyed by the original routing
signature: the tuple of original leaf positions reached in each tree. Every
legal pruning is a coarsening of that signature, so the fitter can evaluate all
candidate compressed models, including each overlapping population's weighted
mean, exactly from merged station summaries.
"""
from dataclasses import dataclass
from fractions import Fraction

from .device import canonical_json, digest
from .prune import original_leaf_position, route_original_leaf


@dataclass(frozen=True)
class CalibrationRow:
    """A local calibration item with its overlapping population memberships."""

    sample_id: str
    values: tuple
    weight: Fraction
    groups: tuple = ()

    def __post_init__(self):
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ValueError('sample id must be a nonempty string')
        object.__setattr__(self, 'weight', Fraction(self.weight))
        if self.weight < 0:
            raise ValueError('weights must be nonnegative')
        groups = tuple(self.groups)
        if any(not isinstance(name, str) or not name for name in groups) \
                or len(set(groups)) != len(groups):
            raise ValueError('group names must be distinct nonempty strings')
        object.__setattr__(self, 'groups', groups)


@dataclass
class Mass:
    weight: Fraction = Fraction(0)
    weighted_score: Fraction = Fraction(0)


def routing_signature(ensemble, values):
    """Original leaf position reached in each tree, in deployment tree order."""
    signature = []
    for _, root in ensemble.trees:
        leaf = route_original_leaf(root, values)
        signature.append(original_leaf_position(root, leaf))
    return tuple(signature)


def original_score(ensemble, values):
    """Ordinary precise ensemble score used as the calibration target."""
    return ensemble.predict(values)


@dataclass(frozen=True)
class StationCalibration:
    """Additive, mergeable station output with no row-level information."""

    station: str
    convention_digest: str
    model_digest: str
    signature_mass: dict
    group_mass: dict
    group_signature_mass: dict
    global_mass: Mass
    row_count: int
    positive_row_count: int

    def as_record(self):
        return {
            'station': self.station,
            'convention_digest': self.convention_digest,
            'model_digest': self.model_digest,
            'signature_mass': {
                canonical_json(list(signature)): {
                    'signature': list(signature),
                    'weight': str(mass.weight),
                    'weighted_score': str(mass.weighted_score),
                }
                for signature, mass in sorted(self.signature_mass.items())
            },
            'group_mass': {
                name: {'weight': str(mass.weight),
                       'weighted_score': str(mass.weighted_score)}
                for name, mass in sorted(self.group_mass.items())
            },
            'group_signature_mass': {
                name: {
                    canonical_json(list(signature)): {
                        'signature': list(signature),
                        'weight': str(mass.weight),
                        'weighted_score': str(mass.weighted_score),
                    }
                    for signature, mass in sorted(entries.items())
                }
                for name, entries in sorted(self.group_signature_mass.items())
            },
            'global_mass': {'weight': str(self.global_mass.weight),
                            'weighted_score': str(self.global_mass.weighted_score)},
            'row_count': self.row_count,
            'positive_row_count': self.positive_row_count,
        }

    @classmethod
    def from_record(cls, record):
        def mass(entry):
            return Mass(Fraction(entry['weight']), Fraction(entry['weighted_score']))

        signature_mass = {
            tuple(int(x) for x in entry['signature']): mass(entry)
            for entry in record['signature_mass'].values()
        }
        group_mass = {name: mass(entry)
                      for name, entry in record['group_mass'].items()}
        group_signature_mass = {
            name: {tuple(int(x) for x in entry['signature']): mass(entry)
                   for entry in entries.values()}
            for name, entries in record['group_signature_mass'].items()
        }
        return cls(
            record['station'], record['convention_digest'], record['model_digest'],
            signature_mass, group_mass, group_signature_mass, mass(record['global_mass']),
            int(record['row_count']), int(record['positive_row_count']))


def build_station_calibration(station, ensemble, convention, rows, model_digest):
    """Aggregate local rows into the only report allowed to leave the station."""
    if not isinstance(station, str) or not station:
        raise ValueError('station id must be a nonempty string')
    signature_mass, group_mass, group_signature_mass = {}, {}, {}
    global_mass = Mass()
    positive = 0
    for row in rows:
        values = ensemble.schema.normalize(row.values)
        score = original_score(ensemble, values)
        signature = routing_signature(ensemble, values)
        if row.weight > 0:
            positive += 1
            mass = signature_mass.setdefault(signature, Mass())
            mass.weight += row.weight
            mass.weighted_score += row.weight * score
            global_mass.weight += row.weight
            global_mass.weighted_score += row.weight * score
            for name in row.groups:
                group = group_mass.setdefault(name, Mass())
                group.weight += row.weight
                group.weighted_score += row.weight * score
                entries = group_signature_mass.setdefault(name, {})
                cell = entries.setdefault(signature, Mass())
                cell.weight += row.weight
                cell.weighted_score += row.weight * score
    return StationCalibration(
        station, convention.digest, model_digest, signature_mass, group_mass,
        group_signature_mass, global_mass, len(rows), positive)


def merge_calibrations(reports):
    """Pool one-round station summaries; rows and memberships never move."""
    if not reports:
        raise ValueError('at least one station report is required')
    first = reports[0]
    signature_mass, group_mass, group_signature_mass = {}, {}, {}
    global_mass = Mass()
    stations, row_count, positive_row_count = set(), 0, 0
    for report in reports:
        if report.convention_digest != first.convention_digest:
            raise ValueError('device convention mismatch across stations')
        if report.model_digest != first.model_digest:
            raise ValueError('original model mismatch across stations')
        if report.station in stations:
            raise ValueError(f'duplicate calibration report for {report.station}')
        stations.add(report.station)
        row_count += report.row_count
        positive_row_count += report.positive_row_count
        for signature, mass in report.signature_mass.items():
            merged = signature_mass.setdefault(signature, Mass())
            merged.weight += mass.weight
            merged.weighted_score += mass.weighted_score
        for name, mass in report.group_mass.items():
            merged = group_mass.setdefault(name, Mass())
            merged.weight += mass.weight
            merged.weighted_score += mass.weighted_score
        for name, entries in report.group_signature_mass.items():
            target = group_signature_mass.setdefault(name, {})
            for signature, mass in entries.items():
                merged = target.setdefault(signature, Mass())
                merged.weight += mass.weight
                merged.weighted_score += mass.weighted_score
        global_mass.weight += report.global_mass.weight
        global_mass.weighted_score += report.global_mass.weighted_score
    return StationCalibration(
        'merged', first.convention_digest, first.model_digest, signature_mass,
        group_mass, group_signature_mass, global_mass, row_count, positive_row_count)


def merged_digest(reports):
    """Digest binding the exact set of station reports consumed by the fitter."""
    return digest([report.as_record()
                   for report in sorted(reports, key=lambda r: r.station)])
