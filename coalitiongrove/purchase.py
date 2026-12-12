"""Online request lifecycle and settlement audit for group purchases."""
from dataclasses import dataclass
from fractions import Fraction

from .domain import UNKNOWN
from .strategy import Policy
from .values import number


class FrozenRequest(RuntimeError):
    """A conflicting report froze the request; it may not be advanced."""


@dataclass(frozen=True)
class Application:
    """The identity of one request for one group."""

    request: str
    group: int
    identity: str


@dataclass(frozen=True)
class Receipt:
    """An accepted completion receipt for one request and one group."""

    request: str
    application: str
    group: int
    values: tuple
    fee: Fraction


@dataclass(frozen=True)
class Charge:
    """One line of the feature service's actual fee record."""

    request: str
    application: str
    amount: Fraction


@dataclass(frozen=True)
class RequestState:
    key: str
    mask: int
    candidates: tuple
    purchased: int
    known: tuple
    pending: object
    completed: tuple
    frozen: bool
    label: object
    fee: Fraction


class Batch:
    """One settlement batch of online requests under a frozen policy."""

    def __init__(self, policy):
        if not isinstance(policy, Policy):
            raise TypeError('a certified Policy is required')
        self.policy = policy
        self._requests = {}
        self._tokens = {}
        self._receipts = {}
        self._rejected = []
        self._counter = 0

    def accept(self, key, declared):
        """Register one request from its declared missing pattern."""
        if not isinstance(key, str) or not key:
            raise ValueError('request key must be a nonempty string')
        if key in self._requests:
            raise ValueError('duplicate request key')
        candidates = self.policy.initial_candidates(declared)
        if not candidates:
            raise ValueError('declared request has no legal row in the domain')
        known = tuple(declared)
        nullmask = sum(1 << i for i, v in enumerate(known) if v is None)
        self._requests[key] = {
            'mask': nullmask,
            'candidates': candidates,
            'purchased': 0,
            'known': known,
            'pending': None,
            'completed': (),
            'frozen': False,
            'label': None,
            'fee': Fraction(0),
        }
        return self.state(key)

    def decide(self, key):
        """Return ``(True, label)`` when pure, or ``(False, group_index)``."""
        self._guard(key)
        request = self._requests[key]
        if request['label'] is not None:
            raise ValueError('request is already classified')
        candidates = request['candidates']
        if len({self.policy.labels[i] for i in candidates}) == 1:
            label = self.policy.labels[candidates[0]]
            request['label'] = label
            return True, label
        group = self.policy.decide(request['purchased'], candidates)
        return False, group

    def apply_for(self, key, group):
        """Request the group the certified policy would buy next.

        The online strategy is the frozen policy, so an application for any
        other group is rejected. A live request may first be pending and then
        return the whole group in one completion receipt.
        """
        self._guard(key)
        request = self._requests[key]
        if request['label'] is not None:
            raise ValueError('request is already classified')
        candidates = request['candidates']
        if len({self.policy.labels[i] for i in candidates}) == 1:
            raise ValueError('request is already classifiable without a purchase')
        group = self.policy.group_index(group) if isinstance(group, str) else group
        if type(group) is not int:
            raise ValueError('unknown purchasable group')
        expected = self.policy.decide(request['purchased'], candidates)
        if group != expected:
            raise ValueError('application does not follow the certified policy')
        if request['purchased'] & (1 << group):
            raise ValueError('group was already acquired for this request')
        if request['pending'] is not None:
            raise ValueError('a group application is already outstanding')
        self._counter += 1
        identity = f'{key}#{self._counter}'
        application = Application(key, group, identity)
        request['pending'] = application
        self._tokens[identity] = application
        return application

    def complete(self, application, values):
        """Consume one completion receipt; reject unrequested or conflicting calls."""
        if not isinstance(application, Application) or application.identity not in self._tokens:
            raise ValueError('report does not correspond to an open application')
        self._guard(application.request)
        key = application.request
        request = self._requests[key]
        offsets = self.policy.feature_offsets[application.group]
        values = self._exact_group(values, offsets)
        self._check_conflict(key, request, application, values, offsets)
        prior = self._receipts.get(application.identity)
        if prior is not None:
            # A resend adds no known field, no fee and no state change. A
            # different value on the same application is a conflict.
            if prior.values != values or prior.group != application.group:
                request['frozen'] = True
                self._rejected.append(('conflict', key, application.identity, values))
                raise FrozenRequest(f'conflicting resend froze request {key}')
            return prior
        if request['pending'] is None or request['pending'].identity != application.identity:
            raise ValueError('report does not correspond to the request application')
        return self._accept(key, request, application, values, offsets)

    def report(self, key, application, values):
        """Route a service report by request and application identity.

        A report naming a pending or accepted application is handled as a
        completion. An identity this request never applied for cannot advance
        it. If its values match the known fields one of the request's groups
        would reveal, it is a contradiction and freezes the request; otherwise
        it is recorded as unsolicited for the settlement audit.
        """
        if key not in self._requests:
            raise ValueError('unknown request key')
        request = self._requests[key]
        identity = application.identity if isinstance(application, Application) else application
        if not isinstance(identity, str) or not identity:
            raise ValueError('application identity must be a nonempty string')
        token = self._tokens.get(identity)
        if token is not None and token.request == key:
            return self.complete(token, values)
        candidate_values = tuple(None if v is None else number(v) for v in values)
        contradiction = self._unsolicited_conflict(request, candidate_values)
        if contradiction:
            request['frozen'] = True
            self._rejected.append(('conflict', key, identity, candidate_values))
            raise FrozenRequest(f'conflicting report froze request {key}')
        self._rejected.append(('unsolicited', key, identity, candidate_values))
        return None

    def _unsolicited_conflict(self, request, values):
        """True when no group the request could buy can explain the report.

        The application identity is unknown, so attribution to a particular
        group is ambiguous whenever several groups share the report width. The
        report is only a contradiction when every such group disagrees with an
        already known value; a report that agrees under any attribution is
        unsolicited but harmless.
        """
        widths = [group for group in range(len(self.policy.groups))
                  if len(self.policy.feature_offsets[group]) == len(values)]
        if not widths:
            return False
        known = request['known']
        for group in widths:
            offsets = self.policy.feature_offsets[group]
            if not any(known[offset] is not UNKNOWN and known[offset] != value
                       for offset, value in zip(offsets, values)):
                return False
        return True

    def _exact_group(self, values, offsets):
        values = tuple(None if v is None else number(v) for v in values)
        if len(values) != len(offsets):
            raise ValueError('completion receipt group width mismatch')
        return values

    def _contradicts(self, request, offsets, values):
        known = request['known']
        return any(known[offset] is not UNKNOWN and known[offset] != value
                   for offset, value in zip(offsets, values))

    def _check_conflict(self, key, request, application, values, offsets):
        conflicts = self._contradicts(request, offsets, values)
        if conflicts or not self.policy.observe(request['candidates'], application.group,
                                                values, request['known']):
            request['frozen'] = True
            self._rejected.append(('conflict', key, application.identity, values))
            raise FrozenRequest(f'conflicting completion froze request {key}')

    def _accept(self, key, request, application, values, offsets):
        request['purchased'] |= 1 << application.group
        request['candidates'] = self.policy.observe(request['candidates'],
                                                    application.group, values,
                                                    request['known'])
        holder = list(request['known'])
        for offset, value in zip(offsets, values):
            holder[offset] = value
        request['known'] = tuple(holder)
        request['completed'] = request['completed'] + (application.identity,)
        fee = self.policy.groups[application.group].fee
        request['fee'] += fee
        request['pending'] = None
        receipt = Receipt(key, application.identity, application.group, values, fee)
        self._receipts[application.identity] = receipt
        return receipt

    def _guard(self, key):
        if key not in self._requests:
            raise ValueError('unknown request key')
        if self._requests[key]['frozen']:
            raise FrozenRequest(f'request {key} is frozen')

    def state(self, key):
        request = self._requests.get(key)
        if request is None:
            raise ValueError('unknown request key')
        return RequestState(key, request['mask'], request['candidates'],
                            request['purchased'], request['known'],
                            request['pending'], request['completed'],
                            request['frozen'], request['label'], request['fee'])

    def receipts(self):
        return tuple(self._receipts.values())

    def rejected(self):
        return tuple(self._rejected)


# -- settlement audit -----------------------------------------------------
@dataclass(frozen=True)
class AuditIssue:
    category: str
    request: object
    application: object
    detail: str


@dataclass(frozen=True)
class AuditReport:
    confirmed: tuple
    incomplete: tuple
    matched: tuple

    def clean(self):
        return not self.confirmed and not self.incomplete


def audit(receipts, charges, *, complete=True):
    """Compare service charges against the batch's accepted purchase receipts.

    The record is matched by request and application identity, never by value
    or group. Each accepted receipt may be charged exactly its group fee once.
    ``complete`` says whether the record is final for the audited receipts:

    * duplicate charges are provable from the record itself, so they are
      confirmed either way;
    * a missing or short charge is confirmed only when the record is complete,
      and otherwise stays in the incomplete audit;
    * a charge for an application with no accepted receipt is classified the
      same way, because a late line can still arrive.

    ``matched`` holds accepted receipts whose charge equals the fee exactly.
    """
    receipts = tuple(receipts)
    accepted = {}
    for receipt in receipts:
        if not isinstance(receipt, Receipt):
            raise TypeError('accepted receipts are required')
        if not isinstance(receipt.request, str) or not receipt.request:
            raise ValueError('a receipt needs a nonempty request identity')
        if not isinstance(receipt.application, str) or not receipt.application:
            raise ValueError('a receipt needs a nonempty application identity')
        if (receipt.request, receipt.application) in accepted:
            raise ValueError('duplicate accepted receipt for one application')
        if receipt.fee < 0:
            raise ValueError('receipt fee must be nonnegative')
        accepted[(receipt.request, receipt.application)] = receipt

    totals = {}
    for charge in charges:
        if not isinstance(charge, Charge):
            raise TypeError('charge records are required')
        if not isinstance(charge.request, str) or not charge.request:
            raise ValueError('a charge needs a nonempty request identity')
        if not isinstance(charge.application, str) or not charge.application:
            raise ValueError('a charge needs a nonempty application identity')
        if charge.amount < 0:
            raise ValueError('charge amount must be nonnegative')
        key = (charge.request, charge.application)
        totals[key] = totals.get(key, Fraction(0)) + charge.amount

    confirmed, incomplete, matched = [], [], []
    for (request, application), receipt in accepted.items():
        charged = totals.get((request, application), Fraction(0))
        if charged > receipt.fee:
            confirmed.append(AuditIssue('duplicate_charge', request, application,
                                        f'charged {charged} for a fee of {receipt.fee}'))
        elif charged < receipt.fee:
            issue = AuditIssue('undercharge', request, application,
                               f'charged {charged} for a fee of {receipt.fee}')
            (confirmed if complete else incomplete).append(issue)
        else:
            matched.append(receipt)

    for (request, application), amount in totals.items():
        if amount == 0 or (request, application) in accepted:
            continue
        issue = AuditIssue('charge_without_receipt', request, application,
                           'charge has no accepted completion receipt')
        (confirmed if complete else incomplete).append(issue)

    return AuditReport(tuple(confirmed), tuple(incomplete), tuple(matched))


def settle(receipts, charges, *, complete=True):
    """Audit and raise when the record confirms any discrepancy.

    An incomplete audit is returned for the caller to resolve; it is never
    reported as a confirmed mismatch.
    """
    report = audit(receipts, charges, complete=complete)
    if report.confirmed:
        raise ValueError('settlement has confirmed discrepancies')
    return report
