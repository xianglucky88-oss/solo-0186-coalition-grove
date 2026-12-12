"""Recover migrated-away leaf scores from archived exact ensemble totals.

The working model endpoints keep the complete tree forks and the retained
leaf scores; only some leaf scores were lost in the migration. Archived
records carry exact rational totals keyed by sample identity with integer
versions, or a withdrawal marker for the same key. Only the highest version
of each key is evidence:

* equal highest-version payloads are the same report and change nothing;
* different highest-version payloads are an archive conflict that parks the
  whole edition for repair, so no inferred score is ever confirmed;
* a withdrawn highest version simply removes that key's constraint, which
  may move a sample back to pending;
* self-contradictory evidence parks the edition for repair as well.

When the edition is self-consistent, a sample score is confirmed exactly
when its row vector lies in the constraint row space; otherwise it stays
pending. The batch planner chooses the fewest ordered retest batches whose
rows make every validation identity determinate, breaking ties by the
lexicographically earliest sequence of batch ids.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from .paths import trace
from .rational_system import RationalSystem
from .tree import Leaf, Split
from .values import number


def _walk_leaves(root):
    """Yield each leaf in left-to-right order with its turn path."""
    stack = [(root, ())]
    while stack:
        node, path = stack.pop()
        if isinstance(node, Leaf):
            yield node, path
        elif isinstance(node, Split):
            stack.append((node.right, path + (False,)))
            stack.append((node.left, path + (True,)))
        else:
            raise TypeError('expected a threshold tree')


def _leaf_layout(root):
    """Map each root-to-leaf turn path to its left-to-right leaf ordinal."""
    return {path: ordinal for ordinal, (_, path) in enumerate(_walk_leaves(root))}


def _leaf_scores(root):
    return tuple(node.score for node, _ in _walk_leaves(root))


@dataclass(frozen=True)
class PartialEnsemble:
    """Complete forks with a declared set of leaf ids whose scores are lost."""

    schema: object
    trees: tuple
    missing: frozenset = frozenset()
    offset: object = 0

    def __post_init__(self):
        trees = tuple((number(weight), root) for weight, root in self.trees)
        for _, root in trees:
            if any(i >= len(self.schema.names) for i in self._feature_indices(root)):
                raise ValueError('tree feature outside the schema')
        missing = frozenset(self.missing)
        layouts = tuple(_leaf_layout(root) for _, root in trees)
        scores = tuple(_leaf_scores(root) for _, root in trees)
        leaf_ids = tuple((tree_index, ordinal)
                         for tree_index, layout in enumerate(layouts)
                         for ordinal in range(len(layout)))
        if any(leaf_id not in leaf_ids for leaf_id in missing):
            raise ValueError('missing leaf id is absent from the forks')
        positions = {leaf_id: position for position, leaf_id in enumerate(leaf_ids)}
        missing_positions = frozenset(positions[leaf_id] for leaf_id in missing)
        retained_facts = []
        for tree_index, ordinal in leaf_ids:
            position = positions[(tree_index, ordinal)]
            if position in missing_positions:
                continue
            unit = [Fraction(0)] * len(leaf_ids)
            unit[position] = Fraction(1)
            retained_facts.append((tuple(unit), number(scores[tree_index][ordinal])))
        object.__setattr__(self, 'trees', trees)
        object.__setattr__(self, 'offset', number(self.offset))
        object.__setattr__(self, 'layouts', layouts)
        object.__setattr__(self, 'leaf_ids', leaf_ids)
        object.__setattr__(self, 'leaf_positions', positions)
        object.__setattr__(self, 'missing_positions', missing_positions)
        object.__setattr__(self, 'retained_facts', tuple(retained_facts))

    @staticmethod
    def _feature_indices(root):
        todo, seen, features = [root], set(), set()
        while todo:
            node = todo.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, Split):
                features.add(node.feature)
                todo.extend((node.left, node.right))
            elif not isinstance(node, Leaf):
                raise TypeError('expected a threshold tree')
        return frozenset(features)

    @property
    def width(self):
        return len(self.leaf_ids)

    def identity(self, values):
        return self.schema.normalize(values)

    def row_vector(self, values):
        """Coefficients of one full input row over the global leaf vector."""
        values = self.schema.normalize(values)
        vector = [Fraction(0)] * self.width
        reached_missing = False
        for tree_index, (weight, root) in enumerate(self.trees):
            _, steps = trace(root, values)
            path = tuple(go_left for _, go_left, _ in steps)
            ordinal = self.layouts[tree_index][path]
            position = self.leaf_positions[(tree_index, ordinal)]
            vector[position] = weight
            reached_missing = reached_missing or position in self.missing_positions
        return tuple(vector), reached_missing

    def direct_score(self, values):
        """Score using retained leaves only; None when the row hits a gap."""
        values = self.schema.normalize(values)
        total = self.offset
        for weight, root in self.trees:
            score, _ = trace(root, values)
            total += weight * score
        return total


@dataclass(frozen=True)
class ArchiveRecord:
    key: str
    version: int
    values: object = None
    total: object = None
    withdrawn: bool = False

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key:
            raise ValueError('archive key must be a nonempty string')
        if type(self.version) is not int:
            raise ValueError('archive version must be an integer')
        if self.withdrawn:
            if self.values is not None or self.total is not None:
                raise ValueError('withdrawn record carries no row or total')
            payload = ('withdrawn',)
        else:
            if self.values is None or self.total is None:
                raise ValueError('active record needs an input row and a total')
            payload = ('total', tuple(self.values), number(self.total))
        object.__setattr__(self, 'total', None if self.total is None else number(self.total))
        object.__setattr__(self, 'payload', payload)


@dataclass(frozen=True)
class ArchiveResolution:
    active: tuple
    withdrawn_keys: frozenset
    conflicts: tuple
    latest_versions: dict

    @property
    def ok(self):
        return not self.conflicts


class EditionConflict(ValueError):
    """Raised when highest-version archive payloads disagree for a key."""

    def __init__(self, conflicts):
        self.conflicts = tuple(conflicts)
        super().__init__(f'archive conflict for keys: {", ".join(key for key, _ in self.conflicts)}')


def resolve_archive(records):
    if isinstance(records, ArchiveResolution):
        return records
    highest = {}
    for record in records:
        if not isinstance(record, ArchiveRecord):
            raise TypeError('expected ArchiveRecord entries')
        current = highest.get(record.key)
        if current is None or record.version > current.version:
            highest[record.key] = record
    active, withdrawn, conflicts, versions = [], set(), [], {}
    for key in sorted(highest):
        winner = highest[key]
        versions[key] = winner.version
        if winner.withdrawn:
            withdrawn.add(key)
            continue
        payloads = {record.payload for record in records
                    if record.key == key and record.version == winner.version}
        if len(payloads) > 1:
            conflicts.append((key, tuple(sorted(payloads, key=repr))))
            continue
        active.append(winner)
    resolution = ArchiveResolution(
        tuple(sorted(active, key=lambda record: record.key)),
        frozenset(withdrawn), tuple(conflicts), dict(sorted(versions.items())))
    if conflicts:
        raise EditionConflict(resolution.conflicts)
    return resolution


def merge_archives(*shards):
    """Concatenate archive shards; version arbitration is order independent."""
    return resolve_archive(tuple(record for shard in shards for record in shard))


@dataclass(frozen=True)
class EditionState:
    ensemble: PartialEnsemble
    resolution: ArchiveResolution
    system: RationalSystem

    @property
    def repair_required(self):
        return self.system.contradictory


def build_edition(ensemble, records):
    resolution = resolve_archive(records)
    equations = list(ensemble.retained_facts)
    for record in resolution.active:
        vector, _ = ensemble.row_vector(record.values)
        equations.append((vector, number(record.total) - ensemble.offset))
    system = RationalSystem.build(
        ensemble.width, equations, unknown_positions=tuple(sorted(ensemble.missing_positions)))
    return EditionState(ensemble, resolution, system)


def partitioned_edition(ensemble, *archive_shards):
    """Build an edition from arbitrary repartitions of the same archive."""
    return build_edition(ensemble, merge_archives(*archive_shards))


@dataclass(frozen=True)
class Inference:
    identity: tuple
    status: str
    score: object

    @property
    def determined(self):
        return self.status in ('direct', 'confirmed')


def infer(edition, values):
    ensemble = edition.ensemble
    identity = ensemble.identity(values)
    vector, hits_missing = ensemble.row_vector(identity)
    if not hits_missing:
        return Inference(identity, 'direct', ensemble.direct_score(identity))
    if edition.repair_required:
        return Inference(identity, 'pending', None)
    score = edition.system.value(vector)
    if score is None:
        return Inference(identity, 'pending', None)
    return Inference(identity, 'confirmed', score + ensemble.offset)


def infer_batch(edition, rows):
    """Deliver one inference per input row; equal identities align exactly."""
    return tuple(infer(edition, row) for row in rows)


@dataclass(frozen=True)
class TestBatch:
    batch_id: str
    rows: tuple

    def __post_init__(self):
        if not isinstance(self.batch_id, str) or not self.batch_id:
            raise ValueError('batch id must be a nonempty string')
        rows = tuple(self.rows)
        object.__setattr__(self, 'rows', rows)


@dataclass(frozen=True)
class ValidationRow:
    values: tuple
    declared_missing: bool = False


@dataclass(frozen=True)
class TargetReport:
    identity: tuple
    declared_missing: bool
    determined: bool


@dataclass(frozen=True)
class BatchPlan:
    feasible: bool
    batch_ids: tuple
    validation: tuple
    billing_count: int

    @property
    def pending_identities(self):
        return tuple(report.identity for report in self.validation if not report.determined)


def _targets(ensemble, validation_rows):
    targets = []
    for item in validation_rows:
        row = item if isinstance(item, ValidationRow) else ValidationRow(tuple(item))
        identity = ensemble.identity(row.values)
        vector, hits_missing = ensemble.row_vector(identity)
        targets.append((identity, row.declared_missing, vector, not hits_missing))
    return tuple(targets)


def _coverage(system, targets):
    return tuple(direct or system.in_span(vector)
                 for _, _, vector, direct in targets)


def plan_batches(edition, batches, validation_rows):
    ensemble = edition.ensemble
    batches = tuple(batches)
    if len({batch.batch_id for batch in batches}) != len(batches):
        raise ValueError('batch ids must be distinct')
    targets = _targets(ensemble, validation_rows)
    base = edition.system
    batch_vectors = []
    for batch in batches:
        vectors = set()
        for row in batch.rows:
            vector, _ = ensemble.row_vector(row)
            vectors.add(vector)
        batch_vectors.append(tuple(vectors))

    def candidate_system(indices):
        vectors = [vector for index in indices for vector in batch_vectors[index]]
        return base.with_vectors(vectors)

    chosen = None
    for size in range(len(batches) + 1):
        feasible = []
        for indices in combinations(range(len(batches)), size):
            system = candidate_system(indices)
            if all(_coverage(system, targets)):
                feasible.append(indices)
        if feasible:
            # Equal cardinality ties break on the lexicographically
            # earliest sequence of batch ids, not their list positions.
            chosen = min(feasible,
                         key=lambda indices: tuple(batches[i].batch_id for i in indices))
            break

    if chosen is not None:
        system = candidate_system(chosen)
        covered = _coverage(system, targets)
        return BatchPlan(
            True, tuple(batches[index].batch_id for index in chosen),
            tuple(TargetReport(identity, declared_missing, determined)
                  for (identity, declared_missing, _, _), determined in zip(targets, covered, strict=True)),
            len(chosen))

    system = candidate_system(tuple(range(len(batches))))
    covered = _coverage(system, targets)
    return BatchPlan(
        False, (),
        tuple(TargetReport(identity, declared_missing, determined)
              for (identity, declared_missing, _, _), determined in zip(targets, covered, strict=True)),
        0)
