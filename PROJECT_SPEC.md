# Coalition Grove 算法规格

按训练背景的条件或替换语义评估树模型联盟，并分解基线、局部贡献、配对交互和分组贡献。

## Trees and rows

An ordered feature schema fixes mask positions. Internal nodes test numeric thresholds and choose a declared branch for `None`. Leaf scores, ensemble weights, and background weights are rational.

## Empirical games

Replacement takes revealed features from the instance and all hidden features jointly from one background row. Conditioning averages only rows matching all revealed values. A fully revealed instance uses its own prediction even at zero empirical support. Other unsupported masks block complete-game attribution.

## Allocation and comparison

Shapley averages feature marginals. The interaction matrix has the individual Shapley values as row sums. Owen allocation respects a complete partition: contributions within a group sum to its quotient-game value. Background contrasts reconcile fixed prediction with moving baseline.

## Scope and limits

All masks are evaluated for a schema of at most 14 features. The prediction budget counts distinct model calls within one game. Counterfactuals search combinations sourced from one donor at a time. Results depend on the supplied empirical background.

## 用路径谓词求稀疏精确归因

`sparse_explain` provides an alternative exact path for empirical replacement semantics. Every leaf predicate describes features forced present or absent, including repeated tests of the same feature. Weighted reference rows with equivalent observed routing are grouped per tree. Möbius coefficients yield direct Shapley values and symmetric pair interactions using exact fractions. The expansion allowance charges entered path nodes and generated term updates. Dense paths can still have exponential expansion; conditional semantics use the existing dense workflow.

## Centralized conditional batch reference

`conditional_batch_reference` is an exact centralized oracle. Query keys must
be distinct, nonempty strings. Output order follows query order, including
queries that share a feature vector. Scores, raw matching weight, and raw
sum of weight times prediction are indexed by the existing coalition masks.
Dividing support mass by total background weight yields the operational
support. Zero-weight rows supply no support. A fully revealed query still has
its own prediction at zero support, while other unsupported masks report
`None`. The whole batch shares one hard budget for predictions of distinct
normalized vectors. An empty query batch reports the total background weight
and uses no predictions.

The reference scans the full background for each mask. It is intended for
bounded comparisons and uses the same model scoring and input semantics as
the ordinary estimator while computing the coalition statistics independently.

## Module map

| Module | Responsibility |
| --- | --- |
| `coalitiongrove/background.py` | Own weighted backgrounds, stable row identity and feature compatibility. |
| `coalitiongrove/baselines.py` | Generate explicit contrasts between replacement and conditional expectations. |
| `coalitiongrove/budget.py` | A hard evaluation cap so incomplete tables never become explanations. |
| `coalitiongrove/coalitions.py` | Bitmask traversal for exact feature coalition games. |
| `coalitiongrove/cohorts.py` | Construct valid cohort-specific reference distributions by row provenance. |
| `coalitiongrove/conditional.py` | Exact empirical conditioning with superset-summed support and score mass. |
| `coalitiongrove/contrast.py` | Explain the change between two compatible games, including their baselines. |
| `coalitiongrove/counterfactual.py` | Find the smallest reference-supported replacement achieving a target score. |
| `coalitiongrove/coverage.py` | Find inclusion-minimal reveal patterns whose empirical support is absent. |
| `coalitiongrove/dividends.py` | Unique pure coalition increments via Möbius inversion. |
| `coalitiongrove/ensemble.py` | Sum weighted leaf scores in one documented additive output scale. |
| `coalitiongrove/explain.py` | Compose game evaluation with an exact per-instance explanation. |
| `coalitiongrove/flatten.py` | Recover per-tree weighted outputs and routes for a given instance. |
| `coalitiongrove/game.py` | Evaluate exact feature games with explicit empirical conditioning semantics. |
| `coalitiongrove/groups.py` | Construct the quotient game of a named feature partition. |
| `coalitiongrove/interactions.py` | Symmetric pair interactions with diagonals carrying remaining main effects. |
| `coalitiongrove/interventional.py` | Replacement semantics preserve the joint distribution of hidden features. |
| `coalitiongrove/matcher.py` | Compute the revealed-feature agreement mask for one reference row. |
| `coalitiongrove/owen.py` | Allocate quotient contributions inside partitions without changing group totals. |
| `coalitiongrove/paths.py` | Evaluate and validate tree paths without recursive traversal. |
| `coalitiongrove/reference.py` | A normalized background view with no zero-weight pseudo-support. |
| `coalitiongrove/replicate.py` | Score multiple instances under one fixed reference distribution. |
| `coalitiongrove/reweight.py` | Adjust reference mass by explicit row identity while preserving support rules. |
| `coalitiongrove/schema.py` | Bound exact coalition width and validate complete model input rows. |
| `coalitiongrove/shapley.py` | Exact marginal-contribution average over feature insertion orders. |
| `coalitiongrove/stability.py` | Track per-feature signed ranges and rank agreement across explanations. |
| `coalitiongrove/summary.py` | Represent one explanation relative to its precisely defined empty coalition. |
| `coalitiongrove/table.py` | Structured game results and a strict completeness boundary. |
| `coalitiongrove/transforms.py` | Superset sums and subset Möbius inversion on a dense Boolean cube. |
| `coalitiongrove/tree.py` | Immutable threshold trees with explicit missing-value routing. |
| `coalitiongrove/values.py` | Normalize finite rational feature and score values without implicit rounding. |
| `coalitiongrove/verify.py` | Independently reconstruct all game values from the pure dividends. |
| `coalitiongrove/weights.py` | Exact probability normalization for empirical reference masses. |
| `coalitiongrove/route_signature.py` | Group reference rows by exactly the routing decisions a tree can observe. |
| `coalitiongrove/path_dividends.py` | Translate compatible leaf predicates into sparse Möbius coefficients. |
| `coalitiongrove/sparse_game.py` | Exact replacement explanations without materializing the coalition table. |
| `coalitiongrove/batch_reference.py` | Compute exact centralized conditional tables for keyed model batches. |
| `coalitiongrove/batch_audit.py` | Compare the centralized batch reference against the operational conditional estimator. |
| `coalitiongrove/domain.py` | Enumerate the declared legal request domain with explicit missing values and purchasable groups. |
| `coalitiongrove/strategy.py` | Certify one group-purchase policy over the whole domain and optimise its reference cost. |
| `coalitiongrove/purchase.py` | Drive the online request lifecycle and audit the service's actual charge record. |

## Whole-domain group-purchase policy

A deployment supplies a finite declared domain of legal complete rows, its
explicit missing values (`None`), any cross-group exclusions, and a positive
weight reference batch over part of that domain. A request declares its
missing pattern and leaves every other feature unknown. Purchasing a group
reveals every feature in it at once and is charged on first acquisition; a
later group that repeats an already known feature keeps that value valid but
is still charged whole.

`strategy.plan` computes one frozen policy. At a state `(purchased groups,
compatible legal rows)` it may stop only when every compatible row has the
same class under the original model threshold, so it never classifies while
two classes are still possible. Otherwise it buys the group minimising exact
expected fee under the reference mass, subject to a per-request fee quota and
optional purchase-count cap. The search covers every declared missing stratum,
including combinations absent from the reference. The policy is certified
offline against every legal row: each row's label must equal the original
model's label. If any stratum cannot be pinned within the allowances,
`plan` returns `deployable=False`; it never publishes a partial policy.

Because each stratum's optimal cost depends only on its sums of reference
mass, reference rows may stay on their stations. `strategy.repartition_check`
reassembles shard-local rows and proves that the optimal fee, deployability
and every per-request decision are unchanged; it also rejects a shard union
that is not the original batch.

`purchase.Batch` is the only online state. It accepts a request's declared
missing pattern, exposes the next certified action, issues an application
identity per group, and accepts a completion receipt only for an application
the request actually opened. A resend adds no known field and no fee. A report
that contradicts a known value or the domain freezes that request; an
unsolicited report never advances it. `purchase.audit` matches the service's
charge record by request and application identity: duplicate charges and
proven short or missing charges are confirmed, while missing evidence in a
non-final record stays in the incomplete audit.

## Fixed-dispatch cohort pooling

A dispatch binds a batch key to distinct shard keys, the model's feature
order and the query keys in delivery order. Each shard owns a disjoint
weighted background. Worker reports carry the cohort's total weight and,
for each query, its exact prediction, conditional values and support
fractions within the cohort. Values on the wire are rational strings.
Source rows and query feature vectors are absent from the report.

The reducer accepts one report per shard in any arrival order. Reports use
the dispatch's complete query order. Equal support fractions across cohorts
permit pooling the conditional values in proportion to cohort weight. If
any coalition's support fractions differ, pooling that dispatch fails.
When all cohorts have zero support, preserve the unsupported partial
coalition and the ordinary full-coalition prediction fallback. No batch is
published on a duplicate, an incomplete dispatch or incompatible evidence.
