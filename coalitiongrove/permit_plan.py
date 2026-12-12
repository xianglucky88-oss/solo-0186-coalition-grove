"""Schedule query groups onto permitted stations within epoch quotas."""
from dataclasses import dataclass


class InfeasibleDispatch(ValueError):
    """No assignment of groups to candidate stations respects the quotas."""


def _keys(sequence, what):
    result = tuple(sequence)
    if any(not isinstance(key, str) or not key for key in result) or len(set(result)) != len(result):
        raise ValueError(f'{what} must be distinct nonempty strings')
    return result


def _ints(sequence, what):
    result = tuple(sequence)
    if any(type(value) is not int or value < 0 for value in result):
        raise ValueError(f'{what} must be nonnegative integers')
    return result


@dataclass(frozen=True)
class StationOffer:
    """One station's pre-dispatch permit accounting for its current epoch."""
    station: str
    quota: int
    reference_permits: int

    def __post_init__(self):
        if not isinstance(self.station, str) or not self.station:
            raise ValueError('station key is required')
        _ints((self.quota, self.reference_permits), 'quota and reference permits')


@dataclass(frozen=True)
class GroupOptions:
    """Deployer candidacy and station reuse flags for one public query group."""
    group: str
    candidates: tuple
    reusable: tuple

    def __post_init__(self):
        if not isinstance(self.group, str) or not self.group:
            raise ValueError('group key is required')
        object.__setattr__(self, 'candidates', _keys(self.candidates, 'candidate stations'))
        object.__setattr__(self, 'reusable', _keys(self.reusable, 'reusable stations'))
        if not set(self.reusable) <= set(self.candidates):
            raise ValueError('reusable stations must be candidates')


def _assignable(paying, candidates, slack):
    """Whether every remaining paying group fits the remaining station slack."""
    slots = tuple(station for station, free in enumerate(slack) for _ in range(free))
    owner = [None] * len(slots)

    def augment(group, seen):
        for slot, station in enumerate(slots):
            if station in candidates[group] and not seen[slot]:
                seen[slot] = True
                if owner[slot] is None or augment(owner[slot], seen):
                    owner[slot] = group
                    return True
        return False

    return all(augment(group, [False] * len(slots)) for group in paying)


def plan_dispatch(offers, options):
    """Assign each group one responsible station within the epoch quotas.

    Every station's nonzero reference contribution needs its reference permits,
    so the only choice is where each group's vector is predicted: assignment to
    a station that can reuse a required permit costs nothing extra, any other
    candidate costs one additional permit. Returns the assignment, aligned with
    `options`, that minimizes the total permits actually occupied; ties break
    to the lexicographically earliest dispatch in published group and station
    order. Raises InfeasibleDispatch when no dispatch fits the quotas.
    """
    offers, options = tuple(offers), tuple(options)
    stations = _keys(tuple(offer.station for offer in offers), 'station keys')
    _keys(tuple(option.group for option in options), 'group keys')
    index = {station: position for position, station in enumerate(stations)}
    slack = []
    for offer in offers:
        if offer.reference_permits > offer.quota:
            raise InfeasibleDispatch(f'{offer.station} cannot cover its reference permits')
        slack.append(offer.quota - offer.reference_permits)
    candidates = []
    for option in options:
        if any(station not in index for station in option.candidates):
            raise ValueError(f'unknown candidate station for {option.group}')
        candidates.append(tuple(sorted(index[station] for station in option.candidates)))
    assignment, paying = [None] * len(options), []
    for group, option in enumerate(options):
        if not option.candidates:
            raise InfeasibleDispatch(f'no candidate station for {option.group}')
        if option.reusable:
            assignment[group] = min(index[station] for station in option.reusable)
        else:
            paying.append(group)
    for position, group in enumerate(paying):
        for station in candidates[group]:
            if slack[station] <= 0:
                continue
            slack[station] -= 1
            if _assignable(paying[position + 1:], candidates, slack):
                assignment[group] = station
                break
            slack[station] += 1
        else:
            raise InfeasibleDispatch(f'no permitted station can serve {options[group].group}')
    return tuple(stations[station] for station in assignment)


@dataclass(frozen=True)
class ScheduledDispatch:
    """Published plan binding real queries to permitted stations for one epoch."""
    batch: str
    features: tuple
    slots: tuple
    queries: tuple
    groups: tuple
    query_group: tuple
    stations: tuple
    epochs: tuple
    quota: tuple
    assignment: tuple

    def __post_init__(self):
        if not isinstance(self.batch, str) or not self.batch:
            raise ValueError('batch key is required')
        features = _keys(self.features, 'feature names')
        if not 1 <= len(features) <= 14:
            raise ValueError('expected a supported feature schema')
        object.__setattr__(self, 'features', features)
        slots = _keys(self.slots, 'slot keys')
        queries = _keys(self.queries, 'query keys')
        if tuple(slot for slot in slots if slot in set(queries)) != queries:
            raise ValueError('real queries must keep their published order within the slots')
        object.__setattr__(self, 'slots', slots)
        object.__setattr__(self, 'queries', queries)
        groups = _keys(self.groups, 'group keys')
        object.__setattr__(self, 'groups', groups)
        query_group = tuple(self.query_group)
        if len(query_group) != len(queries) or any(group not in groups for group in query_group):
            raise ValueError('every real query needs a published group')
        if set(query_group) != set(groups):
            raise ValueError('every group needs at least one real query')
        object.__setattr__(self, 'query_group', query_group)
        stations = _keys(self.stations, 'station keys')
        if not stations:
            raise ValueError('expected stations')
        object.__setattr__(self, 'stations', stations)
        epochs = _ints(self.epochs, 'epochs')
        quota = _ints(self.quota, 'quota')
        if len(epochs) != len(stations) or len(quota) != len(stations):
            raise ValueError('epochs and quota align with the stations')
        object.__setattr__(self, 'epochs', epochs)
        object.__setattr__(self, 'quota', quota)
        assignment = tuple(self.assignment)
        if len(assignment) != len(groups) or any(station not in stations for station in assignment):
            raise ValueError('every group needs exactly one responsible station')
        object.__setattr__(self, 'assignment', assignment)

    @property
    def fillers(self):
        """Wire slots that carry no real query and must never be scored."""
        real = set(self.queries)
        return tuple(slot for slot in self.slots if slot not in real)

    @property
    def station_epoch(self):
        return dict(zip(self.stations, self.epochs))

    @property
    def station_quota(self):
        return dict(zip(self.stations, self.quota))

    @property
    def group_station(self):
        return dict(zip(self.groups, self.assignment))

    @property
    def query_station(self):
        """The one station responsible for each real query's prediction."""
        group_station = self.group_station
        return dict(zip(self.queries, (group_station[group] for group in self.query_group)))


def schedule(batch, features, slots, queries, query_group, offers, options, epochs):
    """Plan the assignment and assemble the dispatch the coordinator publishes."""
    offers, options = tuple(offers), tuple(options)
    assignment = plan_dispatch(offers, options)
    return ScheduledDispatch(batch, features, slots, queries,
                             tuple(option.group for option in options), query_group,
                             tuple(offer.station for offer in offers), epochs,
                             tuple(offer.quota for offer in offers), assignment)
