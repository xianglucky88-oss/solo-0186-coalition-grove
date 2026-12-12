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
| `python3 -m coalitiongrove.purchase_demo` | 全域策略可部署、费用最优、重分片不变且收费审计通过 |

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

## Group-purchase deployment policy

`strategy.plan` certifies one policy over a whole declared domain and returns
either a deployment plan or `deployable=False`. Use it to price a request's
group purchases, then drive requests with `purchase.Batch` and reconcile the
service's charge record with `purchase.audit`.

```python
from coalitiongrove.domain import DeclaredDomain, FeatureGroup, UNKNOWN
from coalitiongrove.strategy import plan, repartition_check
from coalitiongrove.purchase import Batch, Charge, audit

domain = DeclaredDomain.from_values(('segment', 'tier'), {'segment': (0, 1),
                                                          'tier': (0, 1, None)})
groups = (FeatureGroup('profile', ('segment', 'tier'), 2),)
result = plan(model, domain, groups, reference, threshold=1, quota=5)
```

```sh
python3 -m coalitiongrove.purchase_demo
```

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for the declared-domain, receipt and
audit contracts.
