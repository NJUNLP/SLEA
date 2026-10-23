# Experiments

[Home](../README.md) · [Getting started](getting-started.md) · [Analysis](analysis.md) · [Reproducibility](reproducibility.md)

Run commands from the repository root in the configured environment. This guide assumes the [external asset and path setup](getting-started.md#configure-paths) is complete. Editing and preparation load a model and use a GPU; result reporting and most cached analyses do not.

## Default protocol

SLEA writes one shared key/value pair per fact at each edited layer and adds firing-selected neighboring token keys as zero-residual protection pairs. EN-Key writes one English key with the same multilingual target; PL-Key writes one key per language with the corresponding hidden state plus the shared offset. Neither baseline independently optimizes monolingual value objectives.

| Component | Default Qwen3-8B-Base protocol |
|---|---|
| Facts and languages | Multi-CounterFact test; en/zh/fr/ja/de; English-block order, aligned case IDs, then a single offset/count selection without shuffling |
| Layers | MLP down projections 7–11; value layer 11; loss layer 35 |
| Metric | Inverse of lambda times the uncentered second moment; lambda=15000; 100000-sample English Wikipedia assets |
| Value objective | Uniform mean of token-averaged language NLL and reverse-KL, with the original nonsquared offset norm penalty |
| Optimization | Adam learning rate .5; at most 25 forward evaluations and 24 updates; early stop below .05; norm clamp factor 4 |
| Protection | Signed firing threshold .05; union across layers; cap 8 per prompt; one fallback position when all positions are below threshold; alpha=1 |
| Precision | BF16 model forward; FP64 QP, inverse metric, and joint solve; FP32 keys; FP16 neighbor cache |
| Evaluation | Unchanged language-specific two-shot prompts; E/G compare total new/true answer log-likelihoods |
| Locality | Agreement of stripped decoded greedy next-token strings before/after editing, not fact accuracy |
| Aggregation | Uniform fact and language means; `n_edit` and `n_eval` recorded separately; the main command edits and evaluates the same facts |

SLEA uses frozen pre-edit keys. EN-Key and PL-Key recompute keys as successive layer updates are applied. Neighbor capture and residual reads use bare prompts, not the evaluation wrapper. These conventions are intentional parts of the implementation.

The profiles record an explicit context-sampling seed. The historical headline seed was not recoverable, so new runs are not exact historical-seed replications. Generated context strings, asset hashes, code identity, case IDs, and cache usage are recorded externally. See [reproducibility notes](reproducibility.md) for the distinction between executed coverage and agreement with historical numbers.

## Main comparisons

After the two-fact quick start, prepare the 50-fact inputs once:

```bash
CUDA_VISIBLE_DEVICES=0 python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 50 --prepare-only --run-id prepare-n50
```

Run the three arms with the same preparation. These commands may run in separate terminals if independent GPUs are available; on one GPU, use device 0 sequentially.

```bash
CUDA_VISIBLE_DEVICES=0 python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 50 --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n50" \
  --arm slea --run-id slea-n50
CUDA_VISIBLE_DEVICES=1 python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 50 --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n50" \
  --arm en_key --run-id en-key-n50
CUDA_VISIBLE_DEVICES=2 python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 50 --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n50" \
  --arm pl_key --run-id pl-key-n50
python -m slea.report \
  "$SLEA_OUTPUT_ROOT/slea-n50/result.json" \
  "$SLEA_OUTPUT_ROOT/en-key-n50/result.json" \
  "$SLEA_OUTPUT_ROOT/pl-key-n50/result.json"
```

Use new run IDs. If you already completed the optional `slea-n50` example in the README, keep that result rather than overwriting it; use a new ID for any additional execution and adjust the report path accordingly. Preparation is not an evaluated result, and the runner does not checkpoint edited weights or partial evaluations.

### Reuse prepared inputs

`--prepared-run` reuses a successful run's contexts, values, natural-language keys, neighbor keys, and pre-edit predictions. It requires identical ordered facts, assets, and preparation parameters; verifies recorded artifact checksums; and retains producer/consumer source identities across reuse chains. It never slices an edited model's results. Inverse metrics are rebuilt or separately validated for the requested covariance weight.

Older run manifests without artifact checksums require an explicit post-run seal:

```bash
python -m slea.prepared --seal-run "$SLEA_PREPARED_RUN"
```

Here `SLEA_PREPARED_RUN` is the directory of the existing successful run being sealed. The seal is labeled as post-run evidence; it does not claim that a digest existed when the original run was created. Newly produced preparation artifacts already carry their checksums.

## Scales and model profiles

Use `--n 50`, `200`, `500`, or `1000` as appropriate for the profile. A scale means **one joint edit of that many facts**. Do not split the batch into smaller edits and combine their evaluations, or use slices of n=200 results as n=50 editing results.

| Profile | Edit layers | Loss layer | Paper scales |
|---|---|---:|---|
| [qwen3_8b_n50.yaml](../configs/qwen3_8b_n50.yaml) | 7–11 | 35 | 50, 200, 500, 1000 |
| [qwen25_7b.yaml](../configs/qwen25_7b.yaml) | 4–8 | 27 | 200, 500, 1000 |
| [mistral_7b.yaml](../configs/mistral_7b.yaml) | 4–8 | 31 | 200, 500 |
| [qwen3_14b.yaml](../configs/qwen3_14b.yaml) | 9–13 | 39 | 50, 200, 500, 1000 |

Each model needs its own external model/covariance path configuration and matching prepared inputs. Editing forces right padding; Mistral retains its BOS convention, with SentencePiece and Protobuf tokenizer dependencies. Recorded coverage includes the listed three-arm grids, not every possible flag combination on every model.

For main-model n=200 preparation and a protection-budget comparison:

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --prepare-only --run-id prepare-n200
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n200" \
  --arm slim --selector greedy --pins 32 --run-id slim-greedy32-n200
```

## Baselines and ablations

The eleven-method grid includes `slea`, `en_key`, `pl_key`, `no_protection`, `en_protected`, `pl_protected`, `slim` (greedy, 32 pins), `fused` (10 pins), both headline AlphaEdit variants, and `merge_avg`. `merge_mean_native` is a separately audited Merging-style bridge rather than a retroactive twelfth grid condition. Additional controls are separate conditions, not an expanded claim that every variant has a four-scale grid. See the [baseline audit](baseline-audit-20261022.md) for the bridge's target-policy distinction, measured four-scale results, and the LangEdit-style adaptation boundary.

| Arm | Definition |
|---|---|
| `no_protection` | Shared-key solver with unit-M-norm QP keys and no protection pairs |
| `en_protected` | Frozen English keys and English-key firing protection |
| `pl_protected` | Historical S18 routing threshold 2.0, with the actually routed facts recorded |
| `fallback` | Shared-key versus per-language routing; `--tau-weak` defaults to .62 |
| `slim` | `--selector s`, `sdedup`, or `greedy`; `--pins` sets the requested budget |
| `fused` | QP-fused neighbor keys, default ten pins; actual counts, source tokens, and stabilization events recorded |
| `alphaedit_perlang`, `alphaedit_sharedkey` | Raw-covariance null-space projections, threshold .02 and L2=1 |
| `merge_avg` | Five independent clean-start single-language edits with the shared aligned target, then average their weight updates |
| `merge_mean_native` | Five independent clean-start single-language edits with their native per-language targets, then average their weight updates; a labelled Merging-style bridge, not an exact external-paper reproduction |
| `cluster2` | Two shared keys from the original fifteen candidate language splits, duplicated aligned value, union of firing protection positions |

`mean_raw` and `maxmin_natural_norm` are separate unprotected main-model controls for [efficacy calibration](analysis.md#efficacy-calibration), not replacements for the default SLEA key.

### Protection and covariance sweeps

Use `--alpha` for protection strength and `--mom2-update-weight` for covariance weight. Firing arms also accept `--tau` and `--cap`. The alpha-frontier experiment uses alpha values 0, .1, .3, .5, 1, and 2 at n=200/500/1000, with preparation inputs and selected protection positions matched within each scale. See [plotting](analysis.md#paired-statistics-and-alpha-frontier) for complete-point and baseline requirements.

Top-score budgets use `--arm slim --selector s --pins` with 4/8/16/32/64 at n=200/1000. Metric-deduplicated protection uses `--selector sdedup`; its recorded n=200/1000 controls use 32 pins.

### Positional half protection

`--protection-split half` protects the first five neighbor prompts. Its separate held-out score evaluates the last five, without text deduplication. Main all-neighbor locality still uses stripped strings; supplementary held-out locality retains the historical **raw decoded-string** comparison. Repeated prompt text can occur across the two halves, so this is not a guarantee of unseen prompts or entities.

The option applies to firing-based Multi-CounterFact arms `slea`, `en_protected`, `pl_protected`, and `fallback`. For the paper's half-fallback condition:

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --arm fallback --tau-weak .62 \
  --protection-split half --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n200" \
  --run-id half-fallback-n200
```

Full-protection fallback is a different joint edit: slicing its outcomes cannot reproduce half-protection results. See [routing statistics](analysis.md#case-aligned-routing-groups) for strong/weak subgroup comparisons.

### Weighted-value controls

`--value-mode qpcomb|qp_nllkl` retains SLEA keys/protection and changes target construction. Both retain the full five-language batch and English anchor. `qpcomb` separately optimizes one-hot language losses and combines raw offsets with layer-averaged QP coefficients; `qp_nllkl` weights NLL and KL jointly. Raw offsets and coefficients are saved for geometry without repeating optimization or E/G/L later.

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --arm slea --value-mode qp_nllkl \
  --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n200" --run-id value-qp-nllkl-n200
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --arm slea --value-mode qpcomb \
  --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n200" --run-id value-qpcomb-n200
```

These are the two retained paper objectives; the older NLL-only exploratory objective is not part of the public implementation.

### Context and cluster controls

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --arm cluster2 \
  --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n200" --run-id cluster2-n200
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --arm slea --context-seed 20261016 \
  --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n200" --run-id context1-n200
```

Context resampling rebuilds only context templates and natural keys, explicitly reusing values, neighbor representations, and pre-edit predictions from compatible ordinary uniform-value, full-protection SLEA preparation. The two recorded draws use 20261016 and 20261017; they do not recover legacy `seed_id` values, which did not fix random seeds.

The nine-control supplement comprises cluster2, two context draws, Qwen2.5/Mistral fallback at n=200, Qwen3-14B half protection at n=200, and BMIKE fused budgets 1/5/10 at n=100. Use each model's own profile and prepared inputs. These are specific controls, not a new all-model/four-scale grid.

## Fresh-neighborhood evaluation

`--evaluation-neighborhood fresh` generates relation-based prompts from the **full aligned test split** using `--neighbor-seed 20260721`, then applies the requested offset/count. Editing still uses the original protection neighbors. Results end in `_fresh_neighbors` and record both prompt sets, generator identity, seed, and short/empty-group counts.

Using the completed two-fact quick-start run:

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 2 --arm slea \
  --prepared-run "$SLEA_OUTPUT_ROOT/smoke-n2" \
  --evaluation-neighborhood fresh --run-id fresh-slea-n2
```

Disjointness means different strings **within each fact-language group**, not globally unseen entities. The historical locality score for an empty neighbor group remains 1.

Supported arms are `slea`, `en_key`, `pl_key`, `en_protected`, and `pl_protected`, on the main-model Multi-CounterFact profile with full protection and uniform values. Here only, `pl_protected` always writes five language pairs per fact, matching the original B1 control; it does not use the main S18 threshold-routing convention.

The recorded paper grid comprises five methods at n=50/200/500 and SLEA/PL-protected at n=1000. Same-scale methods use identical prompts, pre-edit predictions, and preparation inputs; facts and evaluation prompts are nested across scales. Do not mix fresh-neighbor outputs with ordinary-neighborhood alpha-frontier points or pair different prompt sets as if they were matched measurements.

## Cross-benchmark experiments

Create a separate external path file for each benchmark, using the same schema as the main benchmark. Set `SLEA_BMIKE_PATHS` or `SLEA_MLAKE_PATHS` to its filename. Each path file specifies its own dataset and output root; result paths must use that configured root rather than assuming `SLEA_OUTPUT_ROOT` still points to it.

### BMIKE15

Use [bmike15_qwen3_8b.yaml](../configs/bmike15_qwen3_8b.yaml), with `dataset` pointing to a directory containing `CounterFact_test_parallel.jsonl`. The loader preserves en/zh/fr/ja/de/es/pt/ru/ar/he/fa/hi/tr/vi/id order and filters incomplete cases before applying the offset. The fifteen native-language prompts are unchanged; additional languages retain the English-seed fallback for key-context generation.

- `slea`: no-fallback headline protocol.
- `fallback`: routing with the requested threshold.
- `bmike_qp`, `mean_protected`: separate QP-versus-mean comparison with FP32 protection keys.
- `fused`: explicit positive `--pins`, all fifteen value languages, pure shared key without fallback.

Historical n=200 QP-versus-mean targets were optimized over five languages despite fifteen-language keys. [bmike15_qwen3_8b_value5_n200.yaml](../configs/bmike15_qwen3_8b_value5_n200.yaml) labels that control, permits only `bmike_qp` or `mean_protected`, and adds `_value5` to result conditions. The ordinary profile optimizes all fifteen value languages. These modes do not mutate a global language list.

For fused protection, each neighbor slot combines the corresponding top-ranked token from each language; short prompts repeat their final available rank. This is distinct from the five-language fused-slot policy. Prepare matching n=100 inputs, then set `SLEA_BMIKE_PREPARED_RUN` to that `prepare-bmike-n100` directory under the BMIKE output root:

```bash
python -m slea.run --config configs/bmike15_qwen3_8b.yaml \
  --paths "$SLEA_BMIKE_PATHS" --n 100 --prepare-only --run-id prepare-bmike-n100
python -m slea.run --config configs/bmike15_qwen3_8b.yaml \
  --paths "$SLEA_BMIKE_PATHS" --n 100 --arm fused --pins 5 \
  --prepared-run "$SLEA_BMIKE_PREPARED_RUN" --run-id bmike-fused5-n100
```

Recorded fused budgets are 1, 5, and 10. Mixed-value-language controls remain separately labeled.

### MLaKE

Use [mlake_qwen3_8b.yaml](../configs/mlake_qwen3_8b.yaml), with `dataset` pointing to the raw single-hop directory containing the five `*_qa.json` files. The adapter reconstructs 765 usable entries, preserves the fixed first-200 edit partition, and builds a same-relation non-edited neighbor pool. Those neighbors are held out from the **edit set**, not protection: protection and locality use the same prompts.

The profile's dataset ID is a benchmark label, not a download endpoint. Raw-file hashes identify the local inputs.

```bash
python -m slea.run --config configs/mlake_qwen3_8b.yaml \
  --paths "$SLEA_MLAKE_PATHS" --n 2 --arm slea --run-id mlake-smoke-n2
```

Use `slea`, `en_key`, and `pl_key` for the standard comparison. `--arm source_key --source-language zh` selects a frozen single-source key, also supporting fr/ja/de. Generality is **N/A** because there are no paraphrases. Native QA uses a greedy continuation of at most 20 tokens, lowercase/whitespace normalization, and answer-or-alias containment, not exact match. Raw continuations and aliases allow `slea.report` to reconstruct `qa_e` and `qa_o`.

## Results and experiment coverage

Use [reporting and analysis](analysis.md) to generate tables and figures from completed runs. The [reproducibility guide](reproducibility.md) records which grids were executed, the source checkpoints used, and historical limitations. Numerical variation is reported without changing protocols or silently replacing paper scores. Failed/interrupted attempts and prepared-only runs are not counted as evaluated results.
