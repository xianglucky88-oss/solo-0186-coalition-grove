"""Per-sample device reports carrying full tree-by-tree evidence.

Reports deliberately retain the sample identity so a station can reconcile them
against its local calibration intake.  Every tree records the leaf position
actually reached and the accumulator score after that tree's add and clamp.
"""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class TreeReport:
    tree_index: int
    leaf_position: int
    coefficient: int
    added: object
    score: object


@dataclass(frozen=True)
class DeviceReport:
    key: str
    steps: tuple
    final: object

    def as_record(self):
        return {
            'key': self.key,
            'final': str(self.final),
            'steps': [{'tree_index': step.tree_index,
                       'leaf_position': step.leaf_position,
                       'coefficient': step.coefficient,
                       'added': str(step.added),
                       'score': str(step.score)} for step in self.steps],
        }

    @classmethod
    def from_record(cls, record):
        steps = tuple(TreeReport(int(step['tree_index']),
                                 int(step['leaf_position']),
                                 int(step['coefficient']),
                                 Fraction(step['added']),
                                 Fraction(step['score']))
                      for step in record['steps'])
        return cls(record['key'], steps, Fraction(record['final']))


def build_report(model, key, values):
    """Trace one intake row through the deployed model and publish evidence."""
    normalized = model.schema.normalize(values)
    trace_result = model.trace_normalized(normalized)
    steps = tuple(TreeReport(step.tree_index, step.leaf_position,
                             step.coefficient, step.added, step.score)
                  for step in trace_result.steps)
    return DeviceReport(key, steps, trace_result.final)


def build_reports(model, batch):
    return tuple(build_report(model, row.key, row.values) for row in batch.rows)
