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
| `coalitiongrove/device.py` | Publish the fixed-point start value, finite leaf grid and clipping range, with canonical digests. |
| `coalitiongrove/prune.py` | Enumerate ancestor-closed prunings that preserve surviving thresholds, missing routing and tree order. |
| `coalitiongrove/calibration.py` | Build one-round, mergeable per-signature station masses without moving rows or memberships. |
| `coalitiongrove/compress.py` | Exhaustively fit the exact WSE-minimizing compliant compressed model, or refuse deployment. |
| `coalitiongrove/review.py` | Per-tree step audit, quarantine of bad reports and mergeable verified review summaries. |

## Fixed-point compressed deployment

The device convention is public and exact: a rational starting accumulator, a
finite strictly ordered grid of legal leaf contributions, and an inclusive
clipping range applied after every tree. A pruned tree keeps an ancestor-closed
set of original internal nodes. Each surviving split retains its original
feature, threshold and missing-value branch; removed subtrees become device
leaves, and no tree is removed or reordered. The total number of device leaves
must fit the published budget, with at least one leaf per tree.

Calibration stations never send rows, feature vectors or population
membership tables. They send additive masses keyed by the original routing
signature (the original leaf position reached in each tree) plus per-population
and per-population-per-signature masses. These summaries merge in one round and
are a sufficient statistic: every legal pruning coarsens the same signature, so
the fitter can evaluate every candidate without raw data.

A candidate is compliant only when, for each named population with positive
total weight (overlapping populations checked separately), the clipping-aware
device scores reproduce the original model's weighted mean exactly. Among all
simultaneously compliant candidates the weighted squared difference on
positive-weight samples is minimized with exact rational arithmetic over an
exhaustive finite search. Canonical structure and grid-index keys make
tie-breaking deterministic, so one deployed model gives the same per-row score
under any batching. When no candidate complies, deployment is refused with
explicit reasons.

Post-deployment review reuses the calibration batch. Each verifier
independently holds the deployed model, convention, local rows and the
identity-bearing operational report with the device score after every
accumulation. A correct final score is insufficient: tree order, reached leaf
coverage and each intermediate score are checked, and the first differing tree
position (or a missing item) is reported per sample. Missing, duplicate or
identity-mismatched reports are quarantined and excluded from verified
summaries. Mergeable review summaries carry only additive verified masses,
letting the operator reconcile every listed population mean and the full-batch
weighted squared difference. The ordinary precise scores and batch comparisons
remain available.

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
