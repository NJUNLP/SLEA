# Analysis and figures

[Home](../README.md) · [Getting started](getting-started.md) · [Experiments](experiments.md) · [Reproducibility](reproducibility.md)

These entry points generate measurements from completed runs or explicitly capture additional data. They do not embed paper scores. Use the tested dependency file or install the `analysis` extra for SciPy and Matplotlib.

## Inputs and compute requirements

| Entry point | Inputs | Model computation |
|---|---|---|
| `slea.report` | Result JSONs and sibling manifests | None |
| `slea.stats` | Matched results; optional routing diagnostics | None |
| `slea.plot` | Complete frontier results, or SAE analysis and aggregate tensors | None |
| `slea.value_geometry`, `slea.key_geometry` | Prepared artifacts, asset paths, matching run metadata | CPU cached analysis; no model forwards |
| `slea.calibration` | Candidate/prepared artifacts, calibration and realization runs | CPU cached analysis; no model forwards |
| `slea.value_anchor` | Prepared run and model/assets | GPU value fitting, no ordinary E/G/L |
| `slea.kl_capture` | Prepared run and model/assets | GPU distribution capture, no ordinary E/G/L |
| `slea.run --sae-residual-checkpoint` | Main-model SLEA inputs and SAE checkpoint | GPU editing/evaluation and residual capture |
| `slea.sae_capture` | Model, SAE checkpoint, local sentences | GPU activation capture |
| `slea.sae_analysis` | Residual/profile aggregate tensors | CPU aggregate analysis |

Run commands from the repository root. `SLEA_PATHS_FILE` and `SLEA_OUTPUT_ROOT` come from [path setup](getting-started.md#configure-paths). Examples refer to the n=50 three-arm runs and `prepare-n200` from the [experiment guide](experiments.md#main-comparisons). Where an **edited** n=200 SLEA run is needed, create it separately, with a new run ID:

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --arm slea \
  --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n200" --run-id slea-n200
```

This prerequisite is a model experiment; do not rerun it merely to repeat a cached analysis. Existing compatible completed runs can be used by adjusting the example paths. Every output filename/directory below must be new and outside the checkout; generated output is not saved into `docs/`.

## Result exports

```bash
python -m slea.report \
  "$SLEA_OUTPUT_ROOT/slea-n50/result.json" \
  "$SLEA_OUTPUT_ROOT/en-key-n50/result.json" \
  "$SLEA_OUTPUT_ROOT/pl-key-n50/result.json" \
  --full-precision --output "$SLEA_OUTPUT_ROOT/n50-summary.csv"
```

The report checks completion, sample identity, restored weights, per-prompt metrics, and aggregates. Its default display uses decimal round-half-up to three places. `--full-precision` retains recorded numeric precision and exports model/benchmark, language coverage, value/protection/neighborhood settings, context seed, separate raw held-out locality, timing, and result/manifest/source hashes.

The output must be under an input run's external output root. A result without its matching manifest is not sufficient, and an existing output file is rejected. The full-precision mode was previously verified on thirteen supplementary/calibration/reference rows; [recorded validation](reproducibility.md) is distinct from executing the command on your own inputs.

## Paired statistics and alpha frontier

Statistics require identical ordered facts, assets, languages, and neighborhood protocols. The implementation uses two-sided Wilcoxon on language-mean fact locality, 10000 sequential paired bootstrap draws with `default_rng(20260720)`, and exact two-sided McNemar on fact-language efficacy. SciPy's version and default Wilcoxon method are recorded. Extremely small binomial p-values can underflow to numeric zero; zero output does not mean the mathematical probability is exactly zero.

```bash
python -m slea.stats \
  "$SLEA_OUTPUT_ROOT/slea-n50/result.json" \
  "$SLEA_OUTPUT_ROOT/en-key-n50/result.json" \
  --output "$SLEA_OUTPUT_ROOT/stats-slea-vs-en-n50.json"
```

To render the alpha frontier, first produce all six alpha values (0, .1, .3, .5, 1, 2) at n=200/500/1000 using the [protection sweep](experiments.md#protection-and-covariance-sweeps). The following glob assumes those runs have `frontier-` prefixes:

```bash
python -m slea.plot "$SLEA_OUTPUT_ROOT"/frontier-*/result.json \
  --output "$SLEA_OUTPUT_ROOT/alpha-frontier.png"
```

Include canonical alpha=1 result paths explicitly if they are outside the glob. The plot validates all 18 points, nested facts, and otherwise matching configurations, then exports measured points and source hashes beside the image. Missing points fail by default; `--allow-partial` explicitly labels an incomplete plot and lists missing measurements. No scores are interpolated or copied from the paper.

The horizontal axis is locality; the vertical axis is efficacy. Optional `--baselines` accepts measured EN-Key/PL-Key result paths, checking facts, assets, and preparation settings before adding square/triangle markers. Supply the two baselines at each of the three scales for complete baseline coverage. Metadata records that coverage separately.

The recorded `alpha-frontier-public-v1.png` includes all 18 points and six matched baselines. Earlier partial or axis-swapped plots remain historical checkpoints, not extra independent measurements.

## Case-aligned routing groups

For a same-scale SLEA/fallback comparison, `fallback-n200` below must be a successful full-protection `--arm fallback --n 200 --tau-weak .62` run with matching preparation. Add `--routing-run` to use its recorded strong/weak groups:

```bash
python -m slea.stats "$SLEA_OUTPUT_ROOT/slea-n200/result.json" \
  "$SLEA_OUTPUT_ROOT/fallback-n200/result.json" \
  --routing-run "$SLEA_OUTPUT_ROOT/fallback-n200" \
  --output "$SLEA_OUTPUT_ROOT/routing-groups.json"
```

The routing run must be one of the two inputs. Membership is validated against recorded A_min, threshold, and edit-pair count; records align by case ID, not row position. Outputs include overall/strong/weak means, paired tests, and per-fact locality Pearson correlations.

BMIKE's reported correlation uses only weak/fallback facts, not all facts or language-level rows. New Qwen3-8B groups contain 152 strong and 48 weak facts rather than inheriting historical membership. Half-protection fallback is a distinct edit; full-protection outcomes cannot be sliced into it. See [half-protection instructions](experiments.md#positional-half-protection) and [routing evidence](reproducibility.md#routing-and-additional-controls).

Supplementary p-values are descriptive and are not silently appended to the earlier Holm-correction family. This applies to the fifteen supplementary descriptive comparisons and the additional half-fallback comparisons.

## Value geometry

The CPU diagnostic reads uniform Phase-A values from a successful run and verifies assets, ordered facts, and artifact checksums. It reports offset norms, target cosines, multilingual-pull projections, global language-mean geometry, centered across-fact SVD, and per-fact least-squares projections:

```bash
python -m slea.value_geometry --run "$SLEA_OUTPUT_ROOT/prepare-n200" \
  --paths "$SLEA_PATHS_FILE" --output "$SLEA_OUTPUT_ROOT/value-geometry-n200.json"
```

To compare weighted objectives, first run both [weighted-value controls](experiments.md#weighted-value-controls), then supply their successful run directories:

```bash
python -m slea.value_geometry --run "$SLEA_OUTPUT_ROOT/prepare-n200" \
  --paths "$SLEA_PATHS_FILE" --weighted-runs \
  "$SLEA_OUTPUT_ROOT/value-qp-nllkl-n200" "$SLEA_OUTPUT_ROOT/value-qpcomb-n200" \
  --output "$SLEA_OUTPUT_ROOT/weighted-geometry-n200.json"
```

Only the retained `qp_nllkl` and `qpcomb` paper objectives are required. Worst-language indices are recomputed from the new keys rather than imported from historical labels. This command does not fit values or evaluate the model; anchor fitting and SAE analysis are separate.

The recorded uniform n=200 centered rank-20 variance fraction is 0.20590561628341675. Full per-fact measurements and distinct producer/analysis identities remain in the external records; n=2/n=200 analyses were checked against the original formulas.

## Key geometry and token diagnostics

```bash
python -m slea.key_geometry --run "$SLEA_OUTPUT_ROOT/slea-n200" \
  --paths "$SLEA_PATHS_FILE" --threads 4 --output "$SLEA_OUTPUT_ROOT/key-geometry-n200.json"
python -m slea.key_geometry --run "$SLEA_OUTPUT_ROOT/slea-n50" \
  --paths "$SLEA_PATHS_FILE" --threads 4 --rank4 --token-firing \
  --output "$SLEA_OUTPUT_ROOT/rank4-token-n50.json"
```

Four-model n=200 geometry and Qwen3-8B n=50 probes were executed from verified key/inverse-metric caches. The rank-four subspace is centered global language-mean PCA at each layer; raw keys are projected, and residual QP keys fire against residual language keys.

Subject firing uses the first four neighbors, absolute values, the original span heuristics, and four-decimal rounding before valid-group averaging. Historical S12 last-token diagnostics instead use the first five neighbors and signed values; the matched first-four absolute comparison is labeled separately. These diagnostics do not establish a matched-pin-count, position-only causal editing comparison. All-position caches suffice, so no representation recapture or E/G/L rerun is needed. Cached inverses derive from precomputed second moments, not newly sampled covariance data.

Add `--qp-mean` for QP-versus-mean rotation toward the weakest-language direction, metric-orthogonal decomposition, across-fact language-deviation SVD, and layer-11 language comparisons:

```bash
python -m slea.key_geometry --run "$SLEA_OUTPUT_ROOT/slea-n200" \
  --paths "$SLEA_PATHS_FILE" --qp-mean --threads 4 \
  --output "$SLEA_OUTPUT_ROOT/qp-mean-geometry.json"
```

The recorded n=200 layer-11 QP/mean cosine is .930425574 with population SD .067942977; mean difference-direction cosine toward the weakest-language deviation is .761796688. Both keys have unit metric norm. `s_qp`/`s_mean` are metric numerators, not probabilities or the single-pair response divided by two. Full n=200 and two-fact cached-prefix calculations were checked against 370 original numerical field groups, with maximum difference 2.58e-14.

## Chinese anchor and KL capture

The Chinese-anchor command changes only the anchor used by value optimization and compares targets/offsets. It does not apply an edit or evaluate ordinary E/G/L:

```bash
python -m slea.value_anchor --run "$SLEA_OUTPUT_ROOT/slea-n200" \
  --paths "$SLEA_PATHS_FILE" --anchor zh --run-id anchor-zh-n200
python -m slea.kl_capture --run "$SLEA_OUTPUT_ROOT/slea-n200" \
  --paths "$SLEA_PATHS_FILE" --run-id kl-n200
```

Both n=2 and n=200 checks are recorded. Chinese-anchor mean target/offset cosines are .959369624/.999076401.

KL capture records full FP32 distributions for the base and three frozen-key edited states on 10000 prompts. Original `length-minus-one` and actual final-column readouts are captured in the same forwards. **The second readout is not a fully corrected editing protocol:** both retain legacy left-padded, unshifted subject-state lookup. These are not the main dynamic-key EN/PL baselines. Distribution normalization, per-prompt KL, and weight restoration were checked separately; no ordinary E/G/L was repeated.

## Efficacy calibration

The historical predictor uses a natural-L2-norm mean key and 200-iteration FP64 max-min key, but realized S5c/S89 constructions use an unnormalized FP32 mean and a 50-iteration max-min key. The corresponding public controls are `mean_raw` and `maxmin_natural_norm`, both unprotected and restricted to the main model:

```bash
for arm in mean_raw maxmin_natural_norm; do
  python -m slea.run --config configs/qwen3_8b_n50.yaml \
    --paths "$SLEA_PATHS_FILE" --n 50 --arm "$arm" \
    --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n50" --run-id "cal-$arm-n50"
done
```

Also produce a same-prefix n=50 `no_protection` run, which is held out from calibration fitting:

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 50 --arm no_protection \
  --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n50" --run-id qp-unprotected-n50
export SLEA_QP_UNPROTECTED_N50_RUN="$SLEA_OUTPUT_ROOT/qp-unprotected-n50"
python -m slea.calibration --candidate-run "$SLEA_OUTPUT_ROOT/slea-n200" \
  --calibration-runs "$SLEA_OUTPUT_ROOT/en-key-n50" \
  "$SLEA_OUTPUT_ROOT/cal-mean_raw-n50" "$SLEA_OUTPUT_ROOT/cal-maxmin_natural_norm-n50" \
  --qp-realization "$SLEA_QP_UNPROTECTED_N50_RUN" --paths "$SLEA_PATHS_FILE" \
  --output "$SLEA_OUTPUT_ROOT/calibration.json"
```

Both realizations, two 750-pair fits, and leave-one-construction-out validation were checked. The output separates predictor definitions from actual key definitions, and single-pair from joint candidate responses; no published logistic coefficients are hardcoded. EN outcomes are from the dynamic baseline while its cached response proxy is frozen. The n=200 predictions and held-out n=50 QP observation are not a paired test. Once the realization runs exist, the calibration analysis performs no model forwards.

## SAE capture

These optional workflows require assets beyond ordinary editing. Set:

- `SLEA_SAE_CHECKPOINT`: local layer-11 SAE checkpoint with `W_enc` (65536 by 4096), `W_dec` (4096 by 65536), `b_enc`, and `b_dec`.
- `SLEA_SAE_SENTENCES`: local directory of `mono_{en,zh,fr,ja,de}.jsonl`, with a `text` field per line.

Encoding retains ReLU plus top-100 masking, without decoder-bias centering. The commands do not download sentences or train an SAE.

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 2 --arm slea \
  --prepared-run "$SLEA_OUTPUT_ROOT/smoke-n2" \
  --sae-residual-checkpoint "$SLEA_SAE_CHECKPOINT" --run-id sae-residual-n2
python -m slea.sae_capture --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --sae-checkpoint "$SLEA_SAE_CHECKPOINT" \
  --sentences "$SLEA_SAE_SENTENCES" --n-sentences 2 --run-id sae-profiles-n2
```

Residual capture is restricted to uniform-value, full-protection main-model SLEA. It runs after the joint edit/evaluation and before weight restoration. At bare-prompt subject positions, it computes `base = actual_residual - edited_W @ bare_key` in FP32, then compares `SAE(base + edited_W @ shared_key)` with `SAE(base + edited_W @ cached_language_key)`. Both endpoints are constructed residuals; the baseline is not the observed residual. Capture/encoding batches remain 25/512. Top-100 frequency keeps threshold ties, including the all-features case when the threshold is zero.

The monolingual command loads a fresh unedited model, takes the requested cached-line prefix without re-filtering/deduplication, and captures the last real token with right padding in batches of 64. Outputs are sentence-weighted CPU-FP32 mean activations and nonzero-code frequencies.

Each command uses a new external run directory and records input/output hashes and completion status. Residual runs retain case IDs, prompts, subject positions, and restoration status; monolingual runs retain sentence-prefix identity and unedited-model status. Outputs are `sae_residuals.pt` and `sae_profiles.pt`. Partial runs do not count as completed SAE results, and aggregate analysis alone cannot validate a producer manifest.

The recorded full runs use n=200 residuals and 3000 sentences per language (15000 total). Residual aggregates were reconstructed from sparse per-prompt differences, while monolingual checks verified sentence identities, finite aggregates, and frequency bounds—not independent per-sentence reaggregation. Full validation details are retained in the [evidence record](reproducibility.md#validation-record).

## SAE aggregate analysis and figures

Set `SLEA_SAE_RESIDUALS` and `SLEA_SAE_PROFILES` to the aggregate tensor files from completed capture runs. These are **not SAE model checkpoints**. The analysis expects residual fields `mean_diff`, `mean_absdiff`, `n_per_lang`, `d_sae`, `layer=11`, `topk_sae=100`, and profile fields `mean_act`, `freq`, `n`, with CPU-FP32 vectors for all five languages.

```bash
python -m slea.sae_analysis --residuals "$SLEA_SAE_RESIDUALS" \
  --profiles "$SLEA_SAE_PROFILES" --paths "$SLEA_PATHS_FILE" \
  --output "$SLEA_OUTPUT_ROOT/sae-analysis.json"
python -m slea.plot "$SLEA_OUTPUT_ROOT/sae-analysis.json" --kind sae \
  --residuals "$SLEA_SAE_RESIDUALS" --profiles "$SLEA_SAE_PROFILES" \
  --output "$SLEA_OUTPUT_ROOT/sae-figures"
```

Analysis preserves normalized-profile specificity, top-set Jaccard, union-top1000 Spearman, and the original RandomState draw sequence for direction z-scores. The historical random baseline is **intersection/M, not Jaccard**, and is labeled accordingly.

Historical-input replay matched all 224 numeric fields, validating analysis rather than new activation capture. The new n=200/3000-per-language cross-analysis also matched all 224 field groups; producer manifests and input hashes are bound separately in the external audit. `sae-partc-new-n200-s3000-summary-v2.csv` and the six corresponding figures retain new-versus-historical distinctions.

The renderer produces six PNGs, a measured CSV, scatter feature IDs/ranks, and metadata with input/output hashes and renderer identity. Explicit tensor paths allow relocation while preserving hash checks. Rendering requires no model or dataset directory and refuses existing or symlinked destinations. The recorded public rendering had its plotted series, tied ranks, CSV, and images checked. Aggregate hashes alone do not authenticate model execution; producer audits remain necessary.
