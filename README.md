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

## Compressed fixed-point deployment

A threshold-tree ensemble can be cut down to a device that only accepts a small
number of leaves, a finite leaf-value grid, a public starting accumulator and
inclusive clipping after every tree. `device.DeviceConvention` publishes that
arithmetic envelope; `prune` enumerates every ancestor-closed pruning while
keeping each surviving split's feature, threshold and missing-value direction
verbatim, and `compress.fit_compressed` exhaustively searches prunings and grid
assignments with exact fractions. A candidate is deployable only when every
positive-weight named population, including overlapping ones, keeps its original
weighted mean; among compliant candidates the weighted squared difference is
minimized exactly. If nothing complies, a `Refusal` is returned instead of a
model.

Calibration stays inside each station. A station emits only additive masses
keyed by the original per-tree routing signature (`calibration`), never rows,
features or membership tables; summaries merge in one round and are sufficient
for the exact fit. The deployed model is deterministic, so splitting a real
batch never changes a row's score.

After deployment, `review` independently rechecks each operational report:
tree order, reached leaf coverage and every intermediate accumulated score.
The first differing tree position (or a missing item) is reported per sample;
missing, duplicate or identity-mismatched reports are quarantined. Only
verified rows enter mergeable review summaries that reconcile population means
and the full-batch weighted squared difference.

```sh
python3 -m coalitiongrove.compress_demo fit
python3 -m coalitiongrove.compress_demo refuse
python3 -m coalitiongrove.compress_demo review
```
