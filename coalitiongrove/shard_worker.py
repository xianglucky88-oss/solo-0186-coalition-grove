"""Project a worker-owned reference cohort onto an ordered inference batch."""
from .batch_reference import conditional_batch_reference
from .shard_report import Estimate, ShardReport


def score_shard(batch, shard, model, queries, background, *, max_predictions=100000):
    if not all(isinstance(key, str) and key for key in (batch, shard)):
        raise ValueError('batch and shard keys are required')
    result = conditional_batch_reference(model, queries, background, max_predictions=max_predictions)
    estimates = tuple(Estimate(row.key, row.prediction, row.values,
                               tuple(mass / result.total_weight for mass in row.support_mass))
                      for row in result.samples)
    return ShardReport(batch, shard, model.schema.names, result.total_weight, estimates)
