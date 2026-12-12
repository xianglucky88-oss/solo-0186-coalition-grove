"""Project a station-owned reference cohort onto the scheduled real queries."""
from fractions import Fraction

from .budget import Budget
from .permit_report import MassEstimate, PermitReport, permit_id


def score_scheduled(dispatch, station, model, queries, background, *, max_predictions=100000):
    """Serve the scheduled real queries from one station's local cohort.

    The station holds the real (query key, feature vector) pairs locally and
    never discloses reference rows or query vectors. One permit of the
    station's current epoch is occupied per distinct vector actually scored:
    the nonzero-weight reference vectors first, then each assigned group
    vector that no required permit already covers. Filler slots are never
    scored and never occupy permits.
    """
    if station not in dispatch.stations:
        raise ValueError('station is not part of this dispatch')
    if model.schema != background.schema:
        raise ValueError('model/reference schema mismatch')
    if tuple(model.schema.names) != tuple(dispatch.features):
        raise ValueError('feature order mismatch')
    held = {}
    for key, vector in queries:
        if not isinstance(key, str) or not key or key in held:
            raise ValueError('query keys must be distinct nonempty strings')
        held[key] = model.schema.normalize(vector)
    if set(held) != set(dispatch.queries):
        raise ValueError('station does not hold exactly the real queries')
    group_vector = {}
    for key, group in zip(dispatch.queries, dispatch.query_group):
        if group in group_vector and group_vector[group] != held[key]:
            raise ValueError(f'queries disagree within group {group}')
        group_vector.setdefault(group, held[key])
    budget = Budget(max_predictions)
    epoch, quota = dispatch.station_epoch[station], dispatch.station_quota[station]
    permitted, permits = {}, []

    def score(vector):
        if vector not in permitted:
            if len(permits) >= quota:
                raise ValueError(f'permit quota exceeded for {station}')
            permitted[vector] = budget.score(model, vector)
            permits.append(permit_id(station, epoch, len(permits) + 1))
        return permitted[vector]

    rows = tuple(row for row in background.rows if row.weight > 0)
    estimates = []
    if dispatch.queries:
        for row in rows:
            score(row.values)
        group_station = dispatch.group_station
        for group in dispatch.groups:
            if group_station[group] == station:
                score(group_vector[group])
        width = len(dispatch.features)
        selections = tuple(tuple(i for i in range(width) if mask & (1 << i))
                           for mask in range(1 << width))
        responsible = dispatch.query_station
        for key, group in zip(dispatch.queries, dispatch.query_group):
            target = held[key]
            support_mass, score_mass = [], []
            for indices in selections:
                mass = weighted = Fraction(0)
                for row in rows:
                    if all(row.values[i] == target[i] for i in indices):
                        mass += row.weight
                        weighted += row.weight * permitted[row.values]
                support_mass.append(mass)
                score_mass.append(weighted)
            prediction = permitted[group_vector[group]] if responsible[key] == station else None
            estimates.append(MassEstimate(key, prediction, tuple(support_mass), tuple(score_mass)))
    weight = sum((row.weight for row in background.rows), Fraction(0))
    return PermitReport(dispatch.batch, station, epoch, dispatch.features,
                        weight, tuple(permits), tuple(estimates))
