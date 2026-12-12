# Coalition Grove

Coalition Grove explains additive threshold-tree predictions against weighted empirical background data. It keeps prediction, baseline, feature effects, interactions and group allocations in one rational score scale.

## Run locally

Use Python **3.11.2**. The library uses the standard library and runs offline. Run commands from the repository root.

```sh
python3 --version
python3 -m compileall -q coalitiongrove
python3 -m coalitiongrove.demo interaction
```

## Python example

```python
from coalitiongrove import Background, Ensemble, Leaf, ReferenceRow, Schema, Split, explain

schema = Schema(('feature',))
model = Ensemble(schema, ((1, Split(0, 0, Leaf(2), Leaf(8))),))
reference = Background(schema, (ReferenceRow('low', (0,), 2), ReferenceRow('high', (1,), 1)))
print(explain(model, (1,), reference))
```

## Workflows

| Command | Check |
| --- | --- |
| `python3 -m coalitiongrove.demo interaction` | 交互矩阵行和等于 Shapley 贡献，最终加回预测 |
| `python3 -m coalitiongrove.demo groups` | 组内成员贡献之和等于相应组值 |
| `python3 -m coalitiongrove.demo conditional` | 基线对照可回加且空覆盖名单明确 |
| `python3 -m coalitiongrove.demo contrast` | 模型预测固定，基线差抵消净贡献差 |
| `python3 -m coalitiongrove.demo counterfactual` | 找到达到指定预测方向的最少改动 |
| `python3 -m coalitiongrove.demo budget` | 两份解释均可对账且过小预算抛出 WorkLimit |
| `python3 -m coalitiongrove.demo sparse` | 稀疏游戏能还原每个替换联盟值、贡献和成对矩阵 |
| `python3 -m coalitiongrove.leaf_recovery_demo` | 归档版本裁决、撤回回退与最少补测批选择均可对账 |

## Centralized conditional batch reference

Use `conditional_batch_reference(model, samples, background)` with ordered
`(sample_key, feature_vector)` pairs. The result publishes exact predictions,
conditional values and raw support and score masses, keyed by sample. Run the
reference comparison against the existing conditional workflow:

```sh
python3 -m coalitiongrove.batch_audit
```

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for input contracts and limits.

## Cohort workers and fixed-dispatch pooling

Each worker runs conditional inference over its own reference cohort. Its
report contains sample keys, exact predictions, conditional scores and local
support fractions. The reducer consumes reports without reading reference
rows. This workflow supports fixed dispatches with the same conditional
exposure in every cohort. Unequal exposures are reported explicitly.

```sh
python3 -m coalitiongrove.shard_demo work east > /tmp/grove-east.jsonl
python3 -m coalitiongrove.shard_demo work west > /tmp/grove-west.jsonl
cat /tmp/grove-west.jsonl /tmp/grove-east.jsonl | python3 -m coalitiongrove.shard_demo pool
```

For application queries, use `shard_worker.score_shard` on workers and
`shard_merge.pool` with a `shard_intake.Dispatch` on the reducer.

## Archived leaf-score recovery

When an ensemble migration drops some leaf scores, declare the retained
forks and the missing leaf ids. Archived exact totals resolve per key by
highest integer version; conflicting highest versions park the edition for
repair instead of confirming inferred scores. The batch planner selects the
fewest retest batches that make every validation row determinate:

```python
from coalitiongrove.leaf_recovery import (
    ArchiveRecord, PartialEnsemble, TestBatch, ValidationRow,
    build_edition, infer, plan_batches)

model = PartialEnsemble(schema, trees, missing=frozenset({(0, 1), (1, 1)}))
edition = build_edition(model, [ArchiveRecord('row-1', 1, values, total)])
result = infer(edition, values)            # direct / confirmed / pending
plan = plan_batches(edition, batches, [ValidationRow(values)])
```

Run the offline self-check:

```sh
python3 -m coalitiongrove.leaf_recovery_demo
```
