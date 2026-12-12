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

## Fixed-point device deployment and post-deployment reconciliation

`compress_model` deploys the exact ensemble onto a device with a public total
leaf budget, rational leaf grid, starting accumulator and per-tree clamp
bands.  The retained model is a pruning of the original trees: tree order and
every retained split threshold and missing-value branch are unchanged, while
leaf values are grid coefficients and the accumulator is clamped after every
tree.  For every positive-weight cohort (overlapping cohorts included) the
deployed weighted mean must equal the original mean exactly; among all
compliant models the weighted squared score difference is minimized exactly,
and an infeasible contract raises `DeploymentRejected`.

Stations build mergeable statistics with `build_stats`.  The wire record holds
only additive weight and score-mass aggregates indexed by routing signatures
and cohort labels—no source rows, feature vectors or member lists—and merges
by plain addition in any order.  Deployed scoring is a pure per-row function,
so a request scores identically alone, in one batch or in arbitrary batch
splits.  After deployment, `build_reports` publishes each sample's reached leaf
position and accumulator score after every tree, and `reconcile` replays the
deployed model, quarantining missing, duplicate, identity-mismatched or
tree-by-tree inconsistent reports before merging only verified evidence.

```sh
python3 -m coalitiongrove.device_demo
python3 -I scripts/smoke_device.py
python3 -I scripts/verify_exact.py
python3 -I scripts/verify_nonzero_error.py
python3 -I scripts/verify_clamps.py
```

`verify_exact.py` and `verify_nonzero_error.py` compare the exact solver
against an independent brute-force enumeration, including cases where the best
compliant model still has nonzero squared error.
