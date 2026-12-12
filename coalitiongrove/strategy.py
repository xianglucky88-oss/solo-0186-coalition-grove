"""Optimal per-request group-purchase policies for the whole declared domain.

The online object is a single policy tree. Its decision at a state depends only
on the request's declared missing pattern, the groups already acquired and the
legal rows still compatible with every revealed value. A state may stop only
when all those compatible rows carry the same class under the original model
threshold, so no request is classified while the two classes remain possible.
"""
from dataclasses import dataclass
from fractions import Fraction

from .background import Background
from .domain import UNKNOWN, DeclaredDomain, FeatureGroup
from .values import number


class NotDeployable(RuntimeError):
    """The declared domain cannot be certified within the supplied allowances."""

    def __init__(self, reason, masks=()):
        super().__init__(reason)
        self.reason = reason
        self.masks = tuple(masks)


class PlanningLimit(RuntimeError):
    """The exact search exceeded its configured state cap."""


def classify(score, threshold, boundary='ge'):
    """Apply the original model threshold to one exact score."""
    threshold = number(threshold)
    if boundary == 'ge':
        return score >= threshold
    if boundary == 'gt':
        return score > threshold
    raise ValueError("boundary must be 'ge' or 'gt'")


def _bit_count(value):
    return bin(value).count('1')


def _paid(purchased, fees):
    return sum(fees[i] for i in range(len(fees)) if purchased & (1 << i))


def _reference(domain, reference):
    """Aggregate positive reference mass by exact legal row, partition-independently."""
    if reference is None:
        raise ValueError('a positive-weight reference batch is required')
    if isinstance(reference, Background):
        items = tuple((row.values, row.weight) for row in reference.rows)
    else:
        items = []
        for item in reference:
            if isinstance(item, tuple) and len(item) >= 2:
                items.append((item[0], item[1]))
            elif hasattr(item, 'values') and hasattr(item, 'weight'):
                items.append((item.values, item.weight))
            else:
                raise TypeError('reference entries need values and weight')
    index = {row: i for i, row in enumerate(domain.rows)}
    mass = {}
    total = Fraction(0)
    for values, weight in items:
        vector = tuple(None if v is None else number(v) for v in values)
        if vector not in index:
            raise ValueError('reference row is outside the declared domain')
        weight = number(weight)
        if weight < 0:
            raise ValueError('reference weights must be nonnegative')
        if not weight:
            continue
        mass[index[vector]] = mass.get(index[vector], Fraction(0)) + weight
        total += weight
    if not total:
        raise ValueError('reference batch needs positive total weight')
    return mass, total


@dataclass(frozen=True)
class PurchasePlan:
    """The certified policy plus its exact optimisation certificate."""

    deployable: bool
    policy: object
    expected_cost: object
    total_weight: object
    domain_max_cost: object
    reference_costs: tuple
    domain_costs: tuple
    reason: str = ''

    def require(self):
        if not self.deployable:
            raise NotDeployable(self.reason)
        return self


class Policy:
    """A frozen decision table over (acquired groups, compatible legal rows)."""

    def __init__(self, domain, model, groups, threshold, boundary, quota,
                 max_purchases, actions, reference_mass, reference_total):
        self.domain = domain
        self.model = model
        self.groups = groups
        self.feature_offsets = tuple(tuple(domain.index(name) for name in group.features)
                                     for group in groups)
        self.threshold = threshold
        self.boundary = boundary
        self.quota = quota
        self.max_purchases = max_purchases
        self.actions = dict(actions)
        self.reference_mass = dict(reference_mass)
        self.reference_total = reference_total
        self.labels = tuple(self._classify_row(row) for row in domain.rows)

    def _classify_row(self, row):
        return classify(self.model.predict_normalized(row), self.threshold, self.boundary)

    def initial_candidates(self, declared):
        """Legal rows agreeing with the request's declared missing values.

        Only ``None`` may be declared up front: it is a known value fixed by
        the request. Anything else is unknown until a group completion.
        """
        if len(declared) != len(self.domain.names):
            raise ValueError('declared request width mismatch')
        known = []
        for value in declared:
            if value is UNKNOWN:
                known.append(UNKNOWN)
            elif value is None or (type(value) in (int, float)) or \
                    isinstance(value, Fraction):
                if value is not None:
                    raise ValueError('a request declares only missing values up front')
                known.append(None)
            else:
                raise TypeError('a declared value must be None or UNKNOWN')
        mask = sum(1 << i for i, value in enumerate(known) if value is None)
        return tuple(i for i, row in enumerate(self.domain.rows)
                     if self.domain.null_mask(row) == mask)

    def group_index(self, name):
        for index, group in enumerate(self.groups):
            if group.name == name:
                return index
        raise ValueError(f'unknown group {name!r}')

    def decide(self, purchased, candidates):
        """Return the next group index, or ``None`` when the state is pure."""
        candidates = tuple(candidates)
        if not candidates:
            raise ValueError('a request is inconsistent with the declared domain')
        if len({self.labels[i] for i in candidates}) == 1:
            return None
        try:
            return self.actions[(purchased, candidates)]
        except KeyError:
            raise NotDeployable('policy has no certified action for this state') from None

    def observe(self, candidates, group_index, values, known=None):
        """Filter compatible rows by the completed values of one group.

        A declaration already known from the request is compared against the
        receipt; an unknown feature takes the receipt value. ``None`` is the
        declared missing value and must agree with the legal row's ``None``.
        """
        offsets = self.feature_offsets[group_index]
        values = tuple(None if value is None else number(value) for value in values)
        if len(values) != len(offsets):
            raise ValueError('completion receipt group width mismatch')
        rows = self.domain.rows
        result = []
        for i in candidates:
            row = rows[i]
            agree = True
            for offset, value in zip(offsets, values):
                declared = UNKNOWN if known is None else known[offset]
                if declared is not UNKNOWN and declared is not None:
                    if declared != value:
                        agree = False
                        break
                elif value != row[offset]:
                    agree = False
                    break
            if agree:
                result.append(i)
        return tuple(result)

    def simulate(self, row):
        """Offline certificate simulation for one legal complete row."""
        candidates = tuple(i for i, value in enumerate(self.domain.rows)
                           if self.domain.null_mask(value) == self.domain.null_mask(row))
        purchased = 0
        fee = Fraction(0)
        while True:
            group = self.decide(purchased, candidates)
            if group is None:
                break
            purchased |= 1 << group
            fee += self.groups[group].fee
            observation = tuple(row[offset] for offset in self.feature_offsets[group])
            candidates = self.observe(candidates, group, observation)
            if not candidates:
                raise ValueError('policy reached an empty compatible set')
        if len({self.labels[i] for i in candidates}) != 1:
            raise ValueError('policy stopped on an impure compatible set')
        label = self.labels[candidates[0]]
        if label != self._classify_row(row):
            raise ValueError('policy certificate disagrees with the model label')
        if self.quota is not None and fee > self.quota:
            raise ValueError('policy exceeds the per-request quota')
        if self.max_purchases is not None and _bit_count(purchased) > self.max_purchases:
            raise ValueError('policy exceeds the purchase count allowance')
        return label, fee, purchased


def _plan_mask(domain, rows, refmass, fees, labels, max_quota, max_purchases,
               group_offsets, group_order, state_cap, counter, bought):
    """Exact expected-cost DP for one declared missing stratum."""
    actions = {}
    memo = {}

    def solve(purchased, candidates):
        key = (purchased, candidates)
        if key in memo:
            return memo[key]
        counter[0] += 1
        if counter[0] > state_cap:
            raise PlanningLimit('exact policy search exceeded the state cap')
        pure = len({labels[i] for i in candidates}) == 1
        if pure:
            result = Fraction(0) if max_quota is None or _paid(purchased, fees) <= max_quota else None
            memo[key] = result
            return result
        mass = sum((refmass.get(i, Fraction(0)) for i in candidates), Fraction(0))
        best = None
        best_group = None
        for group in group_order:
            bit = 1 << group
            if purchased & bit:
                continue
            if max_purchases is not None and bought[purchased] + 1 > max_purchases:
                continue
            parts = {}
            for i in candidates:
                observation = tuple(domain.rows[i][offset]
                                    for offset in group_offsets[group])
                parts.setdefault(observation, []).append(i)
            if len(parts) < 2:
                continue
            children = tuple(tuple(sorted(part)) for part in parts.values())
            child_cost = Fraction(0)
            feasible = True
            for child in children:
                value = solve(purchased | bit, child)
                if value is None:
                    feasible = False
                    break
                child_cost += value
            if not feasible:
                continue
            total = fees[group] * mass + child_cost
            if best is None or total < best or (total == best and group < best_group):
                best = total
                best_group = group
        if best is None:
            memo[key] = None
            return None
        # A quota that the cheapest pure state already violates cannot be met
        # by any descendant either, so the exact DP naturally reports failure.
        actions[key] = best_group
        memo[key] = best
        return best

    initial = tuple(rows)
    result = solve(0, initial)
    if result is None:
        return None, actions
    return result, actions


def plan(model, domain, groups, reference, *, threshold, quota=None, boundary='ge',
         max_purchases=None, state_cap=200000):
    """Certify one policy over the whole declared domain and optimise the reference cost."""
    if not isinstance(domain, DeclaredDomain):
        raise TypeError('a DeclaredDomain is required')
    if tuple(model.schema.names) != domain.names:
        raise ValueError('model and declared domain feature names differ')
    groups = tuple(groups)
    if not groups:
        raise ValueError('at least one purchasable group is required')
    if len({group.name for group in groups}) != len(groups):
        raise ValueError('group names must be distinct')
    for group in groups:
        if not isinstance(group, FeatureGroup):
            raise TypeError('groups must be FeatureGroup instances')
        for name in group.features:
            domain.index(name)
    quota = None if quota is None else number(quota)
    if quota is not None and quota < 0:
        raise ValueError('quota must be nonnegative')
    if max_purchases is not None and (type(max_purchases) is not int or max_purchases < 1):
        raise ValueError('max_purchases must be a positive integer')
    threshold = number(threshold)
    refmass, ref_total = _reference(domain, reference)

    fees = tuple(group.fee for group in groups)
    labels = tuple(classify(model.predict_normalized(row), threshold, boundary)
                   for row in domain.rows)
    offsets = tuple(tuple(domain.index(name) for name in group.features)
                    for group in groups)
    order = tuple(sorted(range(len(groups)), key=lambda i: groups[i].name))
    bought = tuple(_bit_count(mask) for mask in range(1 << len(groups)))

    masks = domain.declared_masks()
    actions = {}
    for mask in masks:
        rows = tuple(i for i, row in enumerate(domain.rows)
                     if domain.null_mask(row) == mask)
        counter = [0]
        if quota is None:
            value, part = _plan_mask(domain, rows, refmass, fees, labels, None,
                                     max_purchases, offsets, order, state_cap, counter, bought)
        else:
            value, part = _plan_mask(domain, rows, refmass, fees, labels, quota,
                                     max_purchases, offsets, order, state_cap, counter, bought)
        if value is None:
            reason = f'no policy covers the declared missing stratum {mask}'
            return PurchasePlan(False, None, None, ref_total, None, (), (), reason)
        actions.update(part)

    policy = Policy(domain, model, groups, threshold, boundary, quota,
                    max_purchases, actions, refmass, ref_total)
    reference_costs = []
    domain_costs = []
    domain_max = Fraction(0)
    weighted = Fraction(0)
    matched = 0
    try:
        for i, row in enumerate(domain.rows):
            label, fee, purchased = policy.simulate(row)
            if label != labels[i]:
                raise ValueError('domain certificate label mismatch')
            domain_costs.append((i, label, fee, purchased))
            domain_max = max(domain_max, fee)
            if i in refmass:
                weighted += refmass[i] * fee
                matched += 1
        if matched != len(refmass):
            raise ValueError('reference row was not exercised by the certificate')
        for i in sorted(refmass):
            label, fee, purchased = policy.simulate(domain.rows[i])
            reference_costs.append((i, label, fee, purchased))
    except ValueError as exc:
        return PurchasePlan(False, None, None, ref_total, None, (), (),
                            f'certificate failed: {exc}')
    expected = weighted
    average = weighted / ref_total
    return PurchasePlan(True, policy, average, ref_total, domain_max,
                        tuple(reference_costs), tuple(domain_costs))


def optimal_cost(model, domain, groups, reference, *, threshold, quota=None,
                 boundary='ge', max_purchases=None):
    """Return the certified weighted average fee, or raise ``NotDeployable``."""
    result = plan(model, domain, groups, reference, threshold=threshold, quota=quota,
                  boundary=boundary, max_purchases=max_purchases)
    if not result.deployable:
        raise NotDeployable(result.reason)
    return result.expected_cost


def _entries(reference):
    if isinstance(reference, Background):
        return tuple((row.values, row.weight, row.key, row.cohort) for row in reference.rows)
    result = []
    for item in reference:
        if hasattr(item, 'values') and hasattr(item, 'weight'):
            result.append((item.values, item.weight,
                           getattr(item, 'key', ''), getattr(item, 'cohort', '')))
        else:
            values, weight = item
            result.append((values, weight, '', ''))
    return tuple(result)


def repartition_check(model, domain, groups, reference, shards, **kwargs):
    """Prove that re-sharding the station-local reference changes nothing.

    Reference rows stay on station: each shard contributes only its own rows.
    The assembled shard union must be the original batch exactly (row identity
    and weight), and the certified plan must agree on optimal fee, deployability
    and the per-request classification fee and purchase order.
    """
    reference = _entries(reference)
    merged = []
    keys = {}
    for name, shard in shards:
        if not isinstance(name, str) or not name:
            raise ValueError('shard names must be nonempty strings')
        for values, weight, key, _ in _entries(shard):
            if key:
                if key in keys and keys[key] != (tuple(values), number(weight)):
                    raise ValueError('shards disagree about a reference row key')
                keys[key] = (tuple(values), number(weight))
            merged.append((values, weight, key, name))
    original = {(tuple(values), number(weight)) for values, weight, _, _ in reference}
    merged_rows = {(tuple(values), number(weight)) for values, weight, _, _ in merged}
    if len(merged_rows) != len(original) or merged_rows != original:
        raise ValueError('shard union is not the original reference batch')

    direct = plan(model, domain, groups, reference, **kwargs)
    assembled = plan(model, domain, groups, merged, **kwargs)
    if direct.deployable != assembled.deployable:
        raise ValueError('repartitioning changed deployability')
    if not direct.deployable:
        return {'deployable': False, 'reason': direct.reason}
    if direct.expected_cost != assembled.expected_cost:
        raise ValueError('repartitioning changed the optimal fee')
    if direct.domain_max_cost != assembled.domain_max_cost:
        raise ValueError('repartitioning changed the domain fee ceiling')
    if direct.domain_costs != assembled.domain_costs:
        raise ValueError('repartitioning changed a per-request decision')
    if tuple((i, label, fee, paid) for i, label, fee, paid in direct.reference_costs) != \
            tuple((i, label, fee, paid) for i, label, fee, paid in assembled.reference_costs):
        raise ValueError('repartitioning changed a reference decision')
    return {'deployable': True, 'expected_cost': direct.expected_cost,
            'domain_max_cost': direct.domain_max_cost,
            'requests': tuple((label, fee, paid) for _, label, fee, paid in direct.domain_costs)}
