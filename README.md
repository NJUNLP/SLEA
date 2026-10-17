# SLEA

Research implementation for **One Edit for All Languages: Locality-Preserving Multilingual Knowledge Editing**.

## Status

The scheduled editing grids and supplementary controls have been executed and evidence-checked. The paper-to-repository coverage audit is complete, with explicit document-version, historical-evidence and protocol qualifications below; this is not a claim of complete paper-number agreement or a publication-ready release. The actual experimental environment is verified; installation compatibility on arbitrary machines is outside the acceptance scope. Final publication-version selection, public authorship, citation metadata, and the project license await confirmation. No dataset, model, raw result, or legacy Git history is included.

Public scope follows the final paper's methods, results and necessary supporting comparisons, not the inventory of the research repository. Abandoned exploratory experiments remain outside this checkout.

| Validation | Status |
|---|---|
| Mathematical, data, cache, hook, metric, report, ablation, geometry, SAE capture, calibration, plotting, covariance, and boundary tests | 208 passed at the preceding source checkpoint; the suite was not rerun after paper-scope cleanup |
| Paper-scope cleanup | Seven real n=2 CLI regressions matched preceding metrics and pin selections; installed CLI rejected all seven removed options |
| New small end-to-end experiment | Passed, including final boundary-fix regression |
| Historical-cache n=50 SLEA replay | Matched all 750 fact-language-metric values; not independent cache reconstruction |
| New n=50 three-arm execution and evidence checks | Completed; same case IDs and exact weight restoration verified |
| Fresh-run comparison with historical paper scores | Numerical differences recorded; interpretation reserved for the authors |
| Nonzero-offset end-to-end regression | Passed for two facts at offset 7 |
| Qwen2.5-7B, Mistral-7B-v0.3, Qwen3-14B-Base | All nine SLEA/EN-Key/PL-Key n=2 tests completed and evidence-checked |
| Main-model four scales, three arms | All 12 runs completed; nested facts, per-prompt metrics, and weight restoration verified |
| Cross-model headline scales | All 27 evaluations verified: Qwen2.5 n=200/500/1000, Mistral n=200/500, and Qwen3-14B n=50/200/500/1000 |
| Main-model eleven-method grid | All 44 n=50/200/500/1000 evaluations verified; supplementary controls are counted separately below |
| BMIKE15/MLaKE | Seven MLaKE n=200 and thirteen BMIKE n=100/200 evaluations verified, including three fused budgets and separately labeled value-language controls |
| Weighted-value controls | Both paper objectives at n=200 verified, including raw-offset provenance and common protection positions |
| Alpha frontier | All 18 points at n=200/500/1000 verified; complete measured figure and source tables generated |
| Covariance-weight controls | Four scheduled controls verified; table records explicit weights and three canonical references |
| Top-score protection budgets | All ten points (budgets 4/8/16/32/64 at n=200/1000) verified; combined measured table generated |
| Metric-deduplicated protection | Small GPU test and both n=200/1000 k32 runs verified; measured two-scale table generated |
| Positional half protection and adaptive fallback | Both four-scale grids verified with separate protocol labels and measured tables |
| Uniform and weighted value geometry | n=2/n=200 analyses verified; current two-objective n=200 CLI output agrees with retained prior measurements within the unchanged tolerance, maximum difference 2.39e-7 |
| Key geometry and token firing | Four-model n=200 geometry, Qwen3-8B n=50 rank-four/token probes, and n=200 QP-versus-mean geometry verified from recorded keys, without model reruns |
| Fresh-neighborhood evaluation | Full-dataset prompt parity, seven n=2 checks, and all 17 paper-grid evaluations verified; complete measured table generated |
| SAE aggregate cross-analysis | Historical and new-capture analysis verified against all 224 original field groups; six diagnostics rendered and data-checked through the public CLI |
| SAE residual and monolingual capture | Both small-scale GPU runs, n=200 residual capture, and full 3000-sentence-per-language profiles verified |
| Nine supplementary controls | Cluster2, two context draws, Qwen2.5/Mistral fallback and Qwen3-14B half at n=200; BMIKE fused pins 1/5/10 at n=100; all verified |
| Chinese anchor | n=200 value-only optimization and target/offset geometry verified; no extra E/G/L |
| KL distributions | 10000 prompts, four states and two readout positions verified; legacy-edit limitations retained explicitly |
| Efficacy calibration | Two actual n=50 constructions, two 750-pair proxy definitions, leave-one-construction-out and separate single/joint candidate predictions verified |
| Public result exports | Full-precision protocol/hash CSV, 18-point alpha plot with six matched baselines, and SAE six-figure CLI verified on recorded measurements |
| Covariance reconstruction | All four models passed 128-document original-code parity, 100000-document collection, twenty-matrix audit and separate two-fact downstream acceptance |
| Case-aligned routing analysis | Original three reports and eleven additional paired comparisons verified; half-fallback adds three separately labeled routing reports |
| Actual experimental environment | Verified through the recorded experiments and current-source CLI regressions; arbitrary-machine installation is outside scope |
| Supplementary public-wheel observations | Four real n=2 CLI runs and duplicate-run rejection passed; the cuSPARSELt metadata warning is informational, not a project blocker |
| Additional independent paper controls | Half-fallback n=200 and subgroup evidence verified; max-min n=1000 completed and passed report/artifact checks after its small-scale gates |
| Paper-to-repository coverage | Eight active tables, two figures, one algorithm and supporting text mapped in 37 audit items; version/evidence qualifications are explicit below |

Original validation uses a fresh virtual environment without system site-packages, with an offline snapshot of the host's NVIDIA Torch build. This is the verified reference environment. Separate public-wheel runtime and dependency-check observations are recorded below but are not additional release gates.

## Method and protocol

SLEA writes one shared key/value pair per fact and protects firing-selected neighboring token positions with zero-residual constraints. EN-Key writes one English key with the same multilingual target; PL-Key writes one key per language with the corresponding hidden state plus the shared offset. These baselines are not independently optimized monolingual value objectives.

- Data: Multi-CounterFact test, languages en/zh/fr/ja/de; preserve English-block order, align case IDs, then select the requested offset and count once. There is no shuffle.
- Main model: Qwen3-8B-Base; MLP down-projection layers 7–11; value layer 11; loss layer 35.
- Metric: inverse of lambda times the uncentered second moment, lambda=15000; external English Wikipedia covariance assets use 100000 samples.
- Value objective: uniform mean of token-averaged language NLL and reverse-KL, with the original nonsquared offset norm penalty. Adam learning rate .5; at most 25 forward evaluations and 24 optimizer updates, early stop below .05, norm clamp factor 4.
- Protection: signed firing threshold .05, union across layers, cap 8 per prompt, one fallback position if all positions fall below threshold; alpha=1.
- Model forward: bfloat16. QP, inverse metric, and joint solve: float64. Keys: float32. Neighbor cache: float16.
- Evaluation: unchanged language-specific two-shot prompts; efficacy and generality compare total new/true answer log-likelihoods. Locality compares stripped decoded greedy next-token strings before and after editing; it is not fact accuracy.
- SLEA uses frozen pre-edit keys. EN-Key and PL-Key recompute keys while applying successive layer updates. Neighbor capture and residual reads use the original bare-prompt convention, not the evaluation wrapper.
- Fact and language means are weighted uniformly. Every run records n_edit and n_eval separately; the main command always edits and evaluates the same facts.

The profile records a new explicit context-sampling seed. The historical headline seed was not recoverable, so fresh runs must not be described as exact historical-seed replications. Generated context strings, asset hashes, code identity, case IDs, and cache usage are recorded externally.

## Environment

**The reference environment is verified:** Python 3.12.3, Linux ARM64, NVIDIA GB200, driver 580.95.05, and the NVIDIA Torch 2.11.0/CUDA 13.0 build used for the recorded experiments. Other dependencies are pinned in `requirements-tested.txt`. Acceptance covers this actual experimental environment, not installation on arbitrary machines. Python 3.10+ remains the package's declared requirement, not a claim that every allowed version was validated. Separate supplementary runtime observations use the official public Torch 2.11.0+cu130 wheel.

Set `SLEA_ENV` to an environment location **outside this checkout**. The locally tested setup uses `uv`; provide a compatible CUDA-enabled Torch wheel through `SLEA_TORCH_WHEEL` rather than assuming that a default package-index wheel matches this host:

```bash
uv venv --python 3.12 "$SLEA_ENV"
uv pip install --python "$SLEA_ENV/bin/python" "$SLEA_TORCH_WHEEL"
uv pip install --python "$SLEA_ENV/bin/python" -r requirements-tested.txt
uv pip install --python "$SLEA_ENV/bin/python" --no-build-isolation --no-deps -e .
source "$SLEA_ENV/bin/activate"
python -m pytest -p no:cacheprovider tests
```

The original validation wheel was an offline snapshot of the existing NVIDIA distribution. A separate environment without system site-packages subsequently installed all dependencies from hash-verified public wheels and installed a locally built, non-editable SLEA wheel. From outside the checkout, `python -I -m slea.run` completed real two-fact runs on all four profiles with inherited `PYTHONPATH`, `LD_LIBRARY_PATH` and `PYTHONHOME` removed. Their E/G/L matched the original-environment smoke references: Qwen3-8B 1/1/.94, Qwen2.5 1/1/.98, Mistral 1/1/.97 and Qwen3-14B 1/1/.99. All restored weights; repeated run IDs were rejected without altering results, and an invalid arm was rejected before model loading. These observations cover computation source `e076f7ccd78140a70face9f404e264e76fd16d57d4d7ed848111c99f8dc4a363`.

After paper-scope cleanup, source `d5923cda2347f8a60e91115564d1c7f3a10a5c8590fe561832ea8e99b01aa1e8` passed seven original-environment n=2 CLI regressions: unprotected QP, shared-key AlphaEdit, three retained preservation selectors, and both weighted objectives. Metrics and pin selections matched their prior references; freshly optimized weighted offsets matched exactly. A new non-editable wheel matched the frozen source and passed an additional installed `python -I -m slea.run --value-mode qp_nllkl` n=2 run, measuring 1/1/.94 with exact raw-offset agreement and restored weights. Installed report output, seven removed-option rejections and unchanged-output duplicate-run rejection were observed separately. `paper_scope_complete_20261017.json` binds this scoped acceptance; it is not another four-model or paper-scale grid.

**Supplementary compatibility note, not an acceptance blocker:** the public Torch wheel pins `nvidia-cusparselt-cu13==0.8.0`; that package's ARM64 filename says `manylinux2014_aarch64`, but its internal metadata says `manylinux2014_sbsa`, so `uv pip check` reports one platform incompatibility. The official PyTorch index points to the same archive. No dependency metadata was patched or pinned dependency replaced. The failed dependency-check observation remains recorded and is not relabeled as a pass; it does not invalidate the verified reference environment or block this repository's acceptance. `public_cli_acceptance_20261017.json` retains the supplementary installation, CLI captures, boundary probes and resource records.

`requirements-tested.txt` pins the non-Torch validation dependencies. `pyproject.toml` declares package dependencies, not a claim that every allowed version has been tested. No full EasyEdit installation is required; only selected support functions are included with their supplied notice.

## External assets and paths

Required inputs, all outside the checkout:

1. Qwen3-8B-Base checkpoint and tokenizer, model ID `Qwen/Qwen3-8B-Base`, reference revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`.
2. Multi-CounterFact saved dataset, dataset ID `KazeJiang/Multi-CounterFact`, reference revision `7b36c28fccb2be4fba4a305a21db7b4618d52038`, including `test/state.json`, `test/dataset_info.json`, and the referenced Arrow shard.
3. Five covariance NPZ files for `model.layers.{7..11}.mlp.down_proj_float32_mom2_100000.npz`. They must contain `mom2.count`, `mom2.mom2`, and `sample_size`. The loader reconstructs the moment as sum/count, matching the research code. The explicit reconstruction entry point below has passed full collection and two-fact downstream acceptance for all four model profiles; existing paper-scale editing measurements retain their original covariance assets.

SAE weights are **not needed** for these three editing arms. Optional SAE capture requires a separate layer-11 checkpoint with 65536 features and the existing local monolingual sentence caches described below. Data and model licenses remain separate from the code license, and processed-data redistribution has not been approved.

Copy `configs/paths.example.yaml` to an external location and define its environment variables, or replace them with local paths in that external copy. Set `SLEA_PATHS_FILE` to that file. The input paths, cache root, and output root are independent. `read_only_roots` should include all original source and asset trees. The runner rejects output paths that overlap protected inputs or the checkout.

All model access is local-only. The editing runner performs no model or data download, no implicit covariance regeneration, and no writes to the supplied inputs. Model shards, dataset files, and covariance files receive SHA256 identities. New caches include selected case IDs, input content, parameters, environment versions, and source identity; mismatches are rejected rather than silently reused.

### Explicit covariance reconstruction

`slea.covariance` collects uncentered second moments from a local English Wikipedia snapshot. Supply `SLEA_CORPUS_MANIFEST`, an external JSON containing `repo_id=wikimedia/wikipedia`, `config=20231101.en`, a fixed 40-character `revision`, `num_examples`, and `files` in lexicographic shard order. Each file entry requires `path` and `sha256`; an optional `local_path` overrides its location, otherwise `path` is relative to the manifest. The collector verifies checksums, schema and total rows before sampling. It performs no downloads.

The downloaded validation corpus has 6407814 documents at revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. Original covariance files do not authenticate their corpus revision, so a matching row count alone does not establish historical corpus identity. The original selection is Python `random.Random(1).shuffle` over all row indices, then the first 100000 documents, not the first 100000 Wikipedia articles and not a shuffled token stream.

```bash
python -m slea.covariance --model "$SLEA_MODEL" \
  --corpus-manifest "$SLEA_CORPUS_MANIFEST" --cache-root "$SLEA_COVARIANCE_CACHE" \
  --layers 7 8 9 10 11 --sample-size 128 --output "$SLEA_OUTPUT_ROOT/covariance-smoke"
python -m slea.covariance --model "$SLEA_MODEL" \
  --corpus-manifest "$SLEA_CORPUS_MANIFEST" --cache-root "$SLEA_COVARIANCE_CACHE" \
  --layers 7 8 9 10 11 --sample-size 100000 --output "$SLEA_OUTPUT_ROOT/covariance-full"
```

Use each cross-model profile's layer list for other models. Outputs and the reusable covariance cache must be outside the checkout and input trees, with separate run directories. The code retains default tokenizer special tokens, 4096-token document truncation for the tested profiles, 100-document groups sorted by length, a 12288 padded-token subbatch budget, zero right padding and explicit position IDs. BF16 forwards capture MLP down-projection inputs; valid token rows accumulate `X.T @ X` in FP32. Multiple requested layers share a forward stopping at the highest layer, without changing each layer's accumulation order. The NPZ stores the sum and actual valid-token count, not an already normalized covariance or a division by document count.

Four-model 128-document collections were checked against the original tokenization/collation/moment code with separate stopped forwards for each layer: every element matched exactly. All four 100000-document reconstructions subsequently completed in the original validated environment, using the same selected document identities. All twenty final matrices passed integrity checks and matched their checkpoints exactly. Measured external exports are `covariance-full-v1-summary.csv` and `covariance-full-v1-moment-differences.csv`:

| Model | Valid tokens | Collection seconds | Relative Frobenius difference from historical normalized moments | New-covariance n=2 E/G/L |
|---|---:|---:|---:|---|
| Qwen3-8B | 66873307 | 2315.124 | 4.33%–6.99% | 1 / 1 / .93 |
| Qwen2.5-7B | 66873307 | 4008.567 | 0 on all five layers | 1 / 1 / .98 |
| Mistral-7B | 74253531 | 2897.684 | 0 on all five layers | 1 / 1 / .97 |
| Qwen3-14B | 66873307 | 4051.001 | 0%–1.52% | 1 / 1 / .98 |

Historical Qwen3-8B files count 74619376 tokens; the other three models' counts match their new counts. Numerical equality for Qwen2.5/Mistral concerns the matrices, not NPZ archive hashes. Differences are recorded without an error verdict because historical corpus/environment identity is not authenticated. Four parallel full collections took 67.7 wall minutes and 3.698 supervisor-charged GPU-hours; including all four n=128 reference checks and four downstream smoke runs, this validation used 3.880 charged GPU-hours.

Each fresh two-fact SLEA run passed model/dataset/covariance identity checks, rebuilt all six preparation artifacts, verified finite FP64 inverse metrics and per-prompt aggregates, and restored weights exactly. Old-covariance smoke-reference E/G/L values are 1/1/.94, 1/1/.98, 1/1/.97 and 1/1/.99 in the table's order. Contexts and pre-edit predictions match the corresponding references, but these remain small integration tests, not covariance-only causal comparisons or new paper-scale grids. `covariance_complete_20261017.json` binds all twelve producer/acceptance audits, measured tables, resource records and the fresh 208-test report. Existing paper results still use their original covariance assets and are not relabeled. These checks were completed in the verified reference environment.

For an interrupted run, repeat the same command with `--resume` and its existing output directory. Checkpoints preserve accumulated moments every 100 groups (10000 documents); incomplete work after the last checkpoint is recomputed. Source, corpus, model, environment and numerical settings must match; an exclusive run lock prevents concurrent writers. Completed runs cannot be resumed or overwritten. A new full output can be assigned to an external editing path configuration only after its manifest and validation checks pass.

## End-to-end editing and evaluation

Start with two facts:

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 2 --arm slea --run-id smoke-n2
```

The command fits shared values, captures keys/neighbors, records pre-edit predictions, constructs the edit, evaluates it, restores the original in-memory weights, and writes an external manifest and result. It does not overwrite or save the base checkpoint.

After the smoke run passes, prepare the n=50 inputs once:

```bash
CUDA_VISIBLE_DEVICES=0 python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --prepare-only --run-id prepare-n50
```

Then run the three arms, in separate terminals if independent GPUs are available:

```bash
CUDA_VISIBLE_DEVICES=0 python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --arm slea --run-id slea-n50
CUDA_VISIBLE_DEVICES=1 python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --arm en_key --run-id en-key-n50
CUDA_VISIBLE_DEVICES=2 python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --arm pl_key --run-id pl-key-n50
```

Run IDs must be new: existing output directories are never overwritten. Parallelize separate experiments, not subsets of a joint editing batch. The author has authorized the paper's scales, ablations, and cross-model experiments without the former cumulative GPU-hour cap; all resource use remains recorded. Numerical differences are recorded for author review and do not block independent experiments.

The fitting command is the relevant optimization entry point for SLEA. These commands do not train a base model or an SAE.

## Scales, cross-model profiles, and ablations

Override `--n` with 50, 200, 500, or 1000 for a single joint edit at that scale. Do not split the batch into smaller edits and combine their evaluations.

| Profile | Edit layers | Loss layer | Paper scales |
|---|---|---:|---|
| `configs/qwen3_8b_n50.yaml` | 7–11 | 35 | 50, 200, 500, 1000 |
| `configs/qwen25_7b.yaml` | 4–8 | 27 | 200, 500, 1000 |
| `configs/mistral_7b.yaml` | 4–8 | 31 | 200, 500 |
| `configs/qwen3_14b.yaml` | 9–13 | 39 | 50, 200, 500, 1000 |

Each model needs its own external model and covariance paths. Force right padding for editing; Mistral's BOS convention remains enabled. SentencePiece and Protobuf are included in the dependencies needed by its tokenizer. All profiles passed n=2 tests. All three-arm grids at the listed scales are verified, including the successful new-ID Qwen2.5-7B EN-Key n=1000 retry; earlier interrupted attempts are excluded. The measured `qwen25_7b-three-scales-summary.csv` covers its nine headline evaluations.

`--prepared-run` explicitly reuses a successful run's contexts, values, natural-language keys, neighbor keys, and pre-edit predictions. It requires identical ordered facts, input assets, and preparation parameters, checks previously recorded artifact checksums, and retains originating and consuming source identities across reuse chains. It never slices an edited model's results. Inverse metrics are rebuilt or separately validated for the requested covariance weight. Older run manifests without artifact checksums require an explicit `python -m slea.prepared --seal-run "$SLEA_PREPARED_RUN"`; this creates a separately labeled post-run checksum record, not evidence that a digest existed at original creation.

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --prepare-only --run-id prepare-n200
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n200" \
  --arm slim --selector greedy --pins 32 --run-id slim-greedy32-n200
```

The additional `--arm` choices below passed CPU and n=2 GPU tests. The eleven-method grid is verified at all four scales: `slea`, `en_key`, `pl_key`, `no_protection`, `en_protected`, `pl_protected`, `slim` (greedy, 32 pins), `fused` (10 pins), both headline AlphaEdit variants, and `merge_avg`. The status table separately identifies completed controls and budgets; support for another selector does not imply a measured full grid for that selector.

- `no_protection`: original shared-key solver with unit-M-norm QP keys and no protection pairs.
- `en_protected`: frozen English keys and English-key firing protection.
- `fallback`: shared-key versus per-language routing with `--tau-weak` (default .62).
- `pl_protected`: historical S18 routing threshold 2.0, with actual routed facts recorded.
- `slim`: `--selector s|sdedup|greedy`, with `--pins` controlling the requested budget.
- `fused`: QP-fused neighbor keys, default ten pins; actual counts, selected source tokens, and stabilization events are recorded.
- `alphaedit_perlang`, `alphaedit_sharedkey`: raw-covariance null-space projections, threshold .02 and L2=1.
- `merge_avg`: five independent, clean-start single-language edits using the shared aligned target, followed by averaging their weight updates.

Protection strength and covariance sweeps use `--alpha` and `--mom2-update-weight`. Firing arms also accept `--tau`, `--cap`, and `--protection-split half`; the half protocol preserves first-five positions and evaluates last-five positions without text deduplication. Its supplementary held-out score retains the historical raw decoded-string comparison; main locality retains stripped-string comparison. Outputs retain per-prompt evidence. Genuine n=50 competitor runs must be executed at n=50, not derived from n=200 output slices.

### Supplementary controls

`--arm cluster2` constructs two shared keys per fact from the original fifteen candidate language splits, duplicates the aligned value, and protects the union of their firing positions. `--context-seed` instead rebuilds only context templates and natural keys; values, neighbor representations and pre-edit predictions are explicitly reused. It requires an ordinary full-protection SLEA run and `--prepared-run`.

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --arm cluster2 \
  --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n200" --run-id cluster2-n200
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --arm slea --context-seed 20261016 \
  --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n200" --run-id context1-n200
```

The two verified context draws use 20261016 and 20261017. They are not recoveries of legacy `seed_id` values, which did not fix random seeds. Qwen2.5 and Mistral `--arm fallback --n 200`, and Qwen3-14B `--arm slea --protection-split half --n 200`, are also verified using their respective profiles and model-specific prepared runs. Together with BMIKE's three fused budgets, these form the nine-control supplement, not a new all-model/four-scale grid. Full-precision historical comparisons and fifteen descriptive paired comparisons are external; raw p-values are not combined with the earlier multiple-testing family.

### Fresh-neighborhood evaluation

`--evaluation-neighborhood fresh` builds relation-based prompts from the full aligned test split with `--neighbor-seed 20260721`, then applies the edit-set offset/count. Editing still uses the original protection neighbors. Results carry `_fresh_neighbors` and record both prompt sets, generator identity, seed, and actual short/empty counts. Disjointness means different strings within each fact-language group, not globally unseen entities. The historical empty-group locality score remains 1.

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 2 --arm slea \
  --prepared-run "$SLEA_OUTPUT_ROOT/smoke-n2" \
  --evaluation-neighborhood fresh --run-id fresh-slea-n2
```

The implemented arms are `slea`, `en_key`, `pl_key`, `en_protected`, and `pl_protected`. In this fresh-neighbor experiment only, `pl_protected` always writes five language pairs per fact, matching the original B1 control; it does not use the main S18 threshold-routing convention. CPU tests, full-dataset prompt parity, and seven n=2 GPU checks passed, including an unchanged original-protocol regression and a real empty-neighbor case at nonzero offset. All 17 paper-grid evaluations are verified in `fresh-neighbors-complete-summary.csv`: five methods at n=50/200/500 and SLEA/PL-protected at n=1000. Same-scale methods use identical prompts, pre-edit predictions and preparation inputs; facts and evaluation prompts are nested across scales. The complete audit binds all run identities and 13 same-prompt-set paired comparisons. Do not combine these outputs with ordinary-neighborhood alpha-frontier points or compare different prompt sets as paired measurements.

### Cross-benchmark preparation and MLaKE entry point

The BMIKE15 loader preserves the exact language order en/zh/fr/ja/de/es/pt/ru/ar/he/fa/hi/tr/vi/id and filters incomplete cases before applying the requested offset. Its entries were checked at n=100, n=200, and a nonzero offset. The original ten n=100/200 evaluations and three fused-budget n=100 controls completed with verified metrics/restoration, after their corresponding small-scale tests. Mixed-value-language controls remain explicitly labeled.

Use `configs/bmike15_qwen3_8b.yaml` with an external `dataset` directory containing `CounterFact_test_parallel.jsonl`. `slea` reproduces the no-fallback headline protocol; `fallback` uses the requested threshold. `bmike_qp` and `mean_protected` reproduce the separate QP-versus-mean comparison's float32 protection-key convention. The fifteen native-language prompt sets are unchanged from the research implementation; additional languages retain the original English-seed fallback for key-context generation.

Historical n=200 QP-versus-mean values were optimized over five languages despite fifteen-language keys. `configs/bmike15_qwen3_8b_value5_n200.yaml` represents that separately labeled control and is allowed only with `bmike_qp` or `mean_protected`; result names end in `_value5`. The ordinary profile explicitly optimizes all fifteen value languages. Neither mode mutates a global language list.

BMIKE `--arm fused` requires an explicit positive `--pins` and all fifteen value languages. For each neighbor slot, it fuses the corresponding top-ranked token from each language; short prompts repeat their final available rank. It uses a pure shared key without fallback and is distinct from the five-language fused-slot policy. Verified n=100 budgets are 1, 5 and 10:

```bash
python -m slea.run --config configs/bmike15_qwen3_8b.yaml \
  --paths "$SLEA_BMIKE_PATHS" --n 100 --arm fused --pins 5 \
  --prepared-run "$SLEA_BMIKE_PREPARED_RUN" --run-id bmike-fused5-n100
```

The MLaKE adapter reconstructs all 765 usable entries from the five raw `*_qa.json` single-hop files. It preserves the fixed first-200 edit partition and same-relation non-edited neighbor pool. All reconstructed entries match the historical adapted data. The same neighbor prompts are used for protection and locality; they are held out from the edit set, not from protection.

Set the external path file's `dataset` to the raw single-hop directory. The profile's dataset ID is a benchmark label, not a download endpoint; raw-file content hashes identify the local inputs.

```bash
python -m slea.run --config configs/mlake_qwen3_8b.yaml \
  --paths "$SLEA_MLAKE_PATHS" --n 2 --arm slea --run-id mlake-smoke-n2
```

The MLaKE entry point has passed four n=2 GPU tests and seven n=200 evaluations, including independent QA reaggregation. Use `slea`, `en_key`, and `pl_key` for the standard three arms; `--arm source_key --source-language zh` selects the frozen single-source key control, with fr/ja/de also supported. MLaKE generality is N/A because it has no paraphrases. Native QA scores use a greedy continuation of at most 20 tokens, lowercase/whitespace normalization, and answer-or-alias containment, not exact match. Raw continuations and answer aliases are recorded so `slea.report` can independently reconstruct `qa_e` and `qa_o`.

## Results and verification

Local n=50 validation with newly rebuilt inputs and context seed 20261014 produced these measured aggregates:

| Arm | Efficacy | Generality | Locality |
|---|---:|---:|---:|
| SLEA | 0.976 | 0.974 | 0.906 |
| EN-Key | 0.920 | 0.914 | 0.838 |
| PL-Key | 0.988 | 0.994 | 0.740 |

All twelve Qwen3-8B-Base three-arm runs at n=50/200/500/1000 subsequently completed with per-prompt, restoration, and nested-case checks. Their generated `main-four-scales-summary.csv` retains the complete grid; SLEA at n=200/500/1000 measured E/G/L=0.964/0.957/0.8593, 0.9148/0.895/0.8354, and 0.8092/0.7802/0.82668. The expanded eleven-method grid also completed all 44 evaluations, recorded in `main-method-grid-four-scales-summary.csv`. Full-precision values, historical comparisons, and paired statistics remain in the external run records. The three cross-model headline grids and all nine supplementary controls are verified, including the Qwen2.5-7B EN-Key n=1000 retry. Cached-input geometry, Chinese-anchor values, KL distributions and calibration have also been checked. The coverage audit below separates completed execution from remaining manuscript/evidence qualifications and publication decisions; completed E/G/L evaluations are not rerun for postprocessing.

These are **new-run results, not the paper's original table**. The exported `n50-summary.csv` is generated from the three run directories below. Some values differ from the historical references; these differences are reported without deciding whether they are expected variation or mistakes. That judgment is reserved for the authors. In contrast, a separately labeled historical-cache SLEA replay matched all 750 per-fact/language/metric values. Newly fitted shared values were identical to the historical values, while the resampled language keys differed. This is not a basis for silently replacing the paper's numbers or claiming complete reproduction.

The initial n=50 checkpoint used computation source identity `03a911a5985cbdd6dc21903de9007c5e8e346bb646278737e01526f397af337b` and 33.31 GPU-minutes including preparation and repeated checks. Subsequent runs record their own source identities and additional resource use; the current source has expanded beyond that checkpoint. These editing results predate the separately recorded covariance-reconstruction checks; both used the verified reference environment.

Each external run directory contains:

- `manifest.json`: execution status, parameters, identities, environment, timing, selected facts, cache provenance, and weight-restoration status.
- `contexts.json`: exact sampled key contexts.
- `protection.json`: selected token positions for SLEA.
- `result.json`: measured per-fact/per-language values and per-prompt evidence, only after editing and evaluation finish.

A `prepared` run is not an evaluated result. A failed or interrupted run must not be counted as reproduced. Existing research outputs are historical evidence; newly executed results have `result_origin=new_execution`.

Completed runs can be skipped when continuing an experiment queue. The current runner does not checkpoint edited weights or partial evaluations: an interrupted experiment must restart with a new run ID, reusing compatible pre-edit artifacts where available. Partial logs are not resumable model state; retain their external attempt records rather than merging them into successful measurements.

Recompute and validate a summary directly from the new results:

```bash
python -m slea.report \
  "$SLEA_OUTPUT_ROOT/slea-n50/result.json" \
  "$SLEA_OUTPUT_ROOT/en-key-n50/result.json" \
  "$SLEA_OUTPUT_ROOT/pl-key-n50/result.json"
```

Use `--output` with a new CSV filename under the input runs' external output root to save it. The report checks completion, sample identity, restored weights, per-prompt metrics, and aggregates before printing values. Default display uses decimal round-half-up to three places. Add `--full-precision` to retain recorded numeric precision and export model/benchmark, language coverage, value/protection/neighborhood settings, context seed, separate raw held-out locality, timing and result/manifest/source hashes. This mode was verified on thirteen supplementary/calibration/reference rows. No paper scores are embedded in the calculation.

Acceptance is separated into mathematical tests, input/protocol identity, actual execution, and paper-number agreement. A completed new run alone does not establish agreement with the paper. Differences are recorded, not hidden by altering thresholds, averaging, or datasets.

### Paired statistics and measured figures

Install the `analysis` extra, or use the tested dependency file. The statistics entry point rejects different edit sets and input assets before applying the paper protocol: two-sided Wilcoxon on language-mean fact locality, 10000 sequential paired bootstrap draws with `default_rng(20260720)`, and exact two-sided McNemar on fact-language efficacy. SciPy's version and default Wilcoxon method are recorded rather than assumed identical across installations. Extremely small binomial p-values can underflow to numeric zero; that output is not a claim that the mathematical p-value is exactly zero.

```bash
python -m slea.stats \
  "$SLEA_OUTPUT_ROOT/slea-n50/result.json" \
  "$SLEA_OUTPUT_ROOT/en-key-n50/result.json" \
  --output "$SLEA_OUTPUT_ROOT/stats-slea-vs-en-n50.json"
python -m slea.plot "$SLEA_OUTPUT_ROOT"/frontier-*/result.json \
  --output "$SLEA_OUTPUT_ROOT/alpha-frontier.png"
```

The plot requires all six alpha values (0, .1, .3, .5, 1, 2) at n=200/500/1000, validates nested facts and otherwise matching configurations, and exports its measured points and source hashes beside the image. Include the canonical alpha=1 result paths if they are outside the selected glob. Missing points fail by default; `--allow-partial` explicitly labels an incomplete plot and lists every missing measurement. No scores are interpolated or copied from the paper.

All 18 alpha-frontier evaluations at n=200/500/1000 are verified, including identical preparation inputs and protection positions within each scale. The plot uses locality on the horizontal axis and efficacy on the vertical axis. Optional `--baselines` accepts measured EN-Key/PL-Key result paths, checking matching facts, assets and preparation settings before adding square/triangle markers. The verified `alpha-frontier-public-v1.png` and metadata include all 18 points and six matched baselines; metadata separately records whether baseline coverage is complete. Earlier partial and axis-swapped plots remain labeled checkpoints, not additional independent measurements.

### Case-aligned routing groups

Add `--routing-run` to compare strong/weak subsets using the actual fallback run's diagnostics. The routing run must be one of the two inputs. The command validates membership against recorded A_min, threshold and edit-pair count, aligns by case ID rather than row position, and records overall/strong/weak means, paired tests and per-fact locality Pearson correlations:

```bash
python -m slea.stats "$SLEA_OUTPUT_ROOT/slea-n200/result.json" \
  "$SLEA_OUTPUT_ROOT/fallback-n200/result.json" \
  --routing-run "$SLEA_OUTPUT_ROOT/fallback-n200" \
  --output "$SLEA_OUTPUT_ROOT/routing-groups.json"
```

Three new routing reports and eleven additional claim-level paired comparisons were computed and verified against the original statistical functions without model evaluation. BMIKE's reported correlation uses only weak/fallback facts, not all facts or language-level points. New Qwen3-8B groups contain 152 strong and 48 weak facts rather than copying historical membership.

The historical .712/.771 weak/strong fallback locality values came from `S17_fb_ho`, which protects only the first five neighbor prompts but evaluates all ten. Full-protection fallback results cannot replace that joint half-protection edit by slicing outcomes. The matching new n=200 condition has now completed with `--arm fallback --protection-split half --tau-weak .62`, after a mixed-routing two-fact smoke at .735 exercised both routes. The smoke threshold is not a paper result.

The new half-fallback E/G/L is .978/.981/.751, with raw held-out locality .722. Its 48 weak / 152 strong facts have locality .7008333333 / .7668421053, versus historical .7119148936 / .7713725490 for 47 / 153 facts. All five preparation artifacts match the corresponding existing references, and protected positions exactly equal the first-half subset of the same-threshold full-fallback positions. Three additional routing reports distinguish full-SLEA, half-SLEA and full-fallback comparisons; `half_fallback_complete_20261017.json` binds their 18-row measured table and run evidence. Additional p-values are descriptive and not silently appended to the earlier Holm-correction family.

### Weighted-value controls

`--value-mode qpcomb|qp_nllkl` keeps the SLEA keys/protection and changes only target construction. Both paper controls passed n=2 GPU checks and n=200 evaluations, with per-prompt, restoration, common-protection, and raw-offset artifact checks. They retain the original full five-language batch and English anchor: `qpcomb` separately optimizes one-hot language losses and combines raw offsets with layer-averaged QP coefficients; `qp_nllkl` weights NLL and KL jointly. Raw offsets and coefficients are saved as provenance-bound external artifacts for downstream geometry without repeating optimization or E/G/L.

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 200 --arm slea --value-mode qp_nllkl \
  --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n200" --run-id value-qp-nllkl-n200
```

### Uniform-value geometry

The CPU diagnostic reads the uniform Phase-A values from a successful run, verifies the external assets, ordered facts and artifact checksum, and reports offset norms, target cosines, multilingual-pull projections, global language-mean geometry, centered across-fact SVD, and per-fact least-squares projections:

```bash
python -m slea.value_geometry --run "$SLEA_OUTPUT_ROOT/prepare-n200" \
  --paths "$SLEA_PATHS_FILE" --output "$SLEA_OUTPUT_ROOT/value-geometry-n200.json"
```

The n=2 and n=200 analyses were executed and checked against the retained original formulas. The new n=200 centered rank-20 variance fraction is 0.20590561628341675; full per-fact measurements and separate producer/analysis identities remain external. To include the paper's weighted objectives, supply one successful run for each of `qp_nllkl` and `qpcomb`:

```bash
python -m slea.value_geometry --run "$SLEA_OUTPUT_ROOT/prepare-n200" \
  --paths "$SLEA_PATHS_FILE" --weighted-runs \
  "$SLEA_OUTPUT_ROOT/value-qp-nllkl-n200" "$SLEA_OUTPUT_ROOT/value-qpcomb-n200" \
  --output "$SLEA_OUTPUT_ROOT/weighted-geometry-n200.json"
```

The public analysis requires only these two paper objectives. Worst-language indices are recomputed from the new keys, not imported from historical labels. This command does not fit new values or evaluate the model; anchor-swap fitting and SAE analysis remain separate.

### Cached key geometry and token diagnostics

```bash
python -m slea.key_geometry --run "$SLEA_OUTPUT_ROOT/slea-n200" \
  --paths "$SLEA_PATHS_FILE" --threads 4 --output "$SLEA_OUTPUT_ROOT/key-geometry-n200.json"
python -m slea.key_geometry --run "$SLEA_OUTPUT_ROOT/slea-n50" \
  --paths "$SLEA_PATHS_FILE" --threads 4 --rank4 --token-firing \
  --output "$SLEA_OUTPUT_ROOT/rank4-token-n50.json"
```

The four-model n=200 geometry and Qwen3-8B n=50 probes were executed from verified new key/inverse-metric caches. The rank-four subspace is the centered global language-mean PCA at each layer; raw keys are projected, and residual QP keys fire against residual language keys. Subject firing uses the first four neighbors, absolute values, original span heuristics and four-decimal rounding before valid-group averaging. Historical S12 last-token firing instead uses the first five neighbors and signed values; a matched first-four absolute comparison is labeled separately. All-position caches suffice, so no representation recapture or E/G/L rerun is needed. Cached inverses derive from external precomputed second moments, not newly sampled covariance data.

Add `--qp-mean` for the distinct QP-versus-mean diagnostic, including rotation toward the weakest mean-key language, metric-orthogonal decomposition, across-fact language-deviation SVD and layer-11 per-language comparisons:

```bash
python -m slea.key_geometry --run "$SLEA_OUTPUT_ROOT/slea-n200" \
  --paths "$SLEA_PATHS_FILE" --qp-mean --threads 4 \
  --output "$SLEA_OUTPUT_ROOT/qp-mean-geometry.json"
```

The new n=200 layer-11 QP/mean cosine is .930425574 with population SD .067942977; mean difference-direction cosine toward the weakest-language deviation is .761796688. Both keys have unit metric norm. The retained `s_qp`/`s_mean` fields are metric numerators, not probabilities or the single-pair response divided by two. Full n=200 and two-fact cached-prefix calculations were checked against all 370 original numerical field groups, with maximum difference 2.58e-14. This analysis does not repeat editing or ordinary metrics.

### Chinese anchor, KL and efficacy calibration

The Chinese-anchor command changes only the anchor used by value optimization and compares recorded targets/offsets. It does not apply an edit or evaluate E/G/L:

```bash
python -m slea.value_anchor --run "$SLEA_OUTPUT_ROOT/slea-n200" \
  --paths "$SLEA_PATHS_FILE" --anchor zh --run-id anchor-zh-n200
python -m slea.kl_capture --run "$SLEA_OUTPUT_ROOT/slea-n200" \
  --paths "$SLEA_PATHS_FILE" --run-id kl-n200
```

Both n=2 and n=200 runs were verified. Chinese-anchor mean target/offset cosines are .959369624/.999076401. KL records full float32 distributions for the base and three frozen-key edited states on 10000 prompts, with original `length-minus-one` and actual final-column readouts in the same forwards. **The second readout is not a fully corrected editing protocol:** both retain the legacy left-padded, unshifted subject-state lookup. These are not the main dynamic-key EN/PL baselines. All distributions, normalization, per-prompt KL and restoration were checked; no ordinary E/G/L was repeated.

The original calibration predictor uses a natural-L2-norm mean and 200-iteration float64 max-min key, but the realized S5c/S89 constructions use an unnormalized float32 mean and 50-iteration max-min key. The minimal new controls are therefore `mean_raw` and `maxmin_natural_norm`, both unprotected and restricted to the main model:

```bash
for arm in mean_raw maxmin_natural_norm; do
  python -m slea.run --config configs/qwen3_8b_n50.yaml \
    --paths "$SLEA_PATHS_FILE" --n 50 --arm "$arm" \
    --prepared-run "$SLEA_OUTPUT_ROOT/prepare-n50" --run-id "cal-$arm-n50"
done
python -m slea.calibration --candidate-run "$SLEA_OUTPUT_ROOT/slea-n200" \
  --calibration-runs "$SLEA_OUTPUT_ROOT/en-key-n50" \
  "$SLEA_OUTPUT_ROOT/cal-mean_raw-n50" "$SLEA_OUTPUT_ROOT/cal-maxmin_natural_norm-n50" \
  --qp-realization "$SLEA_QP_UNPROTECTED_N50_RUN" --paths "$SLEA_PATHS_FILE" \
  --output "$SLEA_OUTPUT_ROOT/calibration.json"
```

Set `SLEA_QP_UNPROTECTED_N50_RUN` to a successful same-prefix `--arm no_protection --n 50` run. Both calibration realizations, two 750-pair fits and leave-one-construction-out validation passed independent checks. The output separates historical predictor definitions from actual recorded key definitions and single-pair from joint candidate responses; no published logistic coefficients are hardcoded. QP outcomes are excluded from fitting. EN outcomes still come from the dynamic baseline while its cached response proxy is frozen; n=200 predictions and the held-out n=50 QP observation are not a paired test. The CPU analysis performs no model forwards.

### SAE residual and monolingual capture

These entry points passed CPU synthetic tests, exact comparisons with the original computations across batch boundaries, real-tokenizer/local-input checks, and both real GPU small-scale checks below. The residual run preserved the original edit result and protection positions with exact weight restoration; its aggregates were exactly reconstructed from sparse per-prompt differences. Monolingual checks verified sentence identities, finite activations and frequency bounds, not an independent per-sentence reaggregation. The full monolingual run completed all 15000 sentences with verified input identities, finite aggregates and frequency bounds. The n=200 residual run also completed: its original-neighborhood edit result and protection positions exactly match the canonical run, weights were restored, and all residual aggregates were reconstructed from sparse per-prompt differences. New residual/profile cross-analysis passed comparison with the original computation across all 224 field groups.

Set `SLEA_SAE_CHECKPOINT` to the external layer-11 checkpoint containing `W_enc` (65536 by 4096), `W_dec` (4096 by 65536), `b_enc`, and `b_dec`. Encoding retains ReLU plus top-100 masking, without decoder-bias centering. Set `SLEA_SAE_SENTENCES` to the external directory of `mono_{en,zh,fr,ja,de}.jsonl` files, each containing a `text` field per line.

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 2 --arm slea \
  --prepared-run "$SLEA_OUTPUT_ROOT/smoke-n2" \
  --sae-residual-checkpoint "$SLEA_SAE_CHECKPOINT" --run-id sae-residual-n2
python -m slea.sae_capture --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --sae-checkpoint "$SLEA_SAE_CHECKPOINT" \
  --sentences "$SLEA_SAE_SENTENCES" --n-sentences 2 --run-id sae-profiles-n2
```

Residual capture is restricted to uniform-value, full-protection main-model SLEA. It runs after the joint edit and evaluation, before exact weight restoration. At bare-prompt subject positions, it computes `base = actual_residual - edited_W @ bare_key` in float32, then compares `SAE(base + edited_W @ shared_key)` against `SAE(base + edited_W @ cached_language_key)`. Both endpoints are constructed residuals; the baseline is not the observed residual. Capture/encoding batches remain 25/512. Top-100 frequency retains the original threshold ties, including the all-features case when the threshold is zero.

The separate monolingual command loads a fresh unedited model, takes the first requested cached lines without re-filtering or deduplication, and captures the last real token with right padding in batches of 64. It performs no network collection or SAE training. Results are sentence-weighted CPU-float32 mean activations and nonzero-code frequencies.

Each command uses a new external run directory and records input/output hashes and completion status. Residual runs retain case IDs, prompt strings, subject-token positions, and restoration status; monolingual runs retain sentence-prefix identities and unedited-model status. Outputs are `sae_residuals.pt` and `sae_profiles.pt`, respectively. A failed or partial run is not a completed SAE result; aggregate analysis alone does not validate its producer manifest.

### Aggregate-only SAE analysis

The CPU entry point accepts residual aggregates (`mean_diff`, `mean_absdiff`, `n_per_lang`, `d_sae`, `layer=11`, `topk_sae=100`) and monolingual profiles (`mean_act`, `freq`, `n`). Feature vectors must be CPU float32 tensors for all five languages. These are aggregate files, not SAE model checkpoints.

```bash
python -m slea.sae_analysis --residuals "$SLEA_SAE_RESIDUALS" \
  --profiles "$SLEA_SAE_PROFILES" --paths "$SLEA_PATHS_FILE" \
  --output "$SLEA_OUTPUT_ROOT/sae-analysis.json"
```

It preserves normalized-profile specificity, top-set Jaccard, union-top1000 Spearman, and the original RandomState draw sequence for direction z-scores. The historical random-baseline formula is intersection/M, not Jaccard, and is labeled accordingly. Historical-input replay matched all 224 numeric fields; that validates the analysis implementation, not new model editing or activation capture. Outputs record both input hashes and this limitation. Small and paper-scale SAE capture are verified. New-input cross-analysis of n=200 residuals and 3000 sentences per language matched the original computation across all 224 field groups; producer manifests and input hashes are bound in the external audit. The measured `sae-partc-new-n200-s3000-summary-v2.csv` and six figures under `sae-partc-new-n200-s3000-figures-v2` retain new-versus-historical distinctions. The public renderer retains these clarified labels and panel definitions without changing measurements:

```bash
python -m slea.plot "$SLEA_OUTPUT_ROOT/sae-analysis.json" --kind sae \
  --residuals "$SLEA_SAE_RESIDUALS" --profiles "$SLEA_SAE_PROFILES" \
  --output "$SLEA_OUTPUT_ROOT/sae-figures"
```

This produces six PNGs, a measured CSV, scatter feature IDs/ranks and metadata containing input/output hashes and the renderer identity. Explicit tensor paths allow relocation while preserving hash checks. It needs no model or dataset directory and refuses existing or symlinked output destinations. The public command was run on the new n=200/3000-per-language artifacts: all plotted series were checked, union-specific tied ranks independently reconstructed, the CSV matched the earlier verified renderer, and the images were inspected. Aggregate hashes alone do not authenticate model execution; the separate producer audits remain necessary.

## Paper-to-repository coverage

The audit follows the active inclusion graphs of the supplied `main.tex` and `supplement.tex`, using stable LaTeX labels rather than assuming the compiled PDFs are current. It found eight tables, two figures and one algorithm. The external `paper-alignment-20261017/coverage-final.json` maps 37 table/figure/text/protocol items to public entry points and hashed evidence; `run-index-final.json` binds 160 retained execution records, including repeated controls/captures, **not 160 independent paper conditions**. Historical outputs and excluded exploratory runs are not reclassified as new public results.

| Paper item | Public entry point | Recorded coverage and qualification |
|---|---|---|
| Main Table 1, `tab:main` | `slea.run`, `slea.report` | Eight methods at four scales: 32 cells, contained in the eleven-method grid; new n=50 competitor edits are genuine |
| Main Table 2, `tab:ablation` | `slea.run --arm` with `no_protection`, `en_protected` or `pl_protected`; `slea.report` | Six cells at n=200/1000; full-scale versions are in the appendix grid |
| Appendix Table 1, `tab:genfull` | `slea.run`, `slea.report` | All 44 method/scale cells, with E/G/L; overlaps the main tables |
| Main Figure 2, `fig:alpha_frontier` | `slea.run --alpha`, `slea.plot` | Eighteen measured operating points and six matched baselines; public renderer verified |
| Appendix Table 2, `tab:crossmodel` | `slea.run` with model profiles, `slea.report` | All 24 listed cells; three additional Qwen3-14B n=500 evaluations support the prose, giving 27 in total |
| Appendix Table 3, `tab:crossbench` | `slea.run` with BMIKE/MLaKE profiles, `slea.report` | Six headline cells; native MLaKE QA and BMIKE value-language controls are separately labeled |
| Appendix Table 4, `tab:precond` | `slea.run --mom2-update-weight`, `slea.report` | Five n=1000 table rows; additional n=500 PL-Key control supports the prose |
| Appendix Table 5, `tab:heldout` | `slea.run --protection-split half`, `slea.report`, `slea.stats --routing-run` | Five half-protection rows and recorded subgroup inputs; positional overlap, raw held-out scoring and full-versus-half comparison remain explicit |
| Appendix Table 6, `tab:valuesep` | `slea.run --value-mode`, `slea.value_geometry`, `slea.report` | Uniform, joint QP NLL+KL and QP-combined separate offsets at n=200; uses current LaTeX, not obsolete PDF rows |
| Main Figure 1 and Algorithm 1 | `slea.run` | Conceptual overview and procedure, not missing empirical plots |

Supporting text also maps to executed context draws, paired statistics, four-model key geometry, QP-versus-mean geometry, SAE capture/analysis, Chinese-anchor fitting, uniform/weighted value geometry, calibration, fresh neighbors, rank-four probes, KL distributions, protection budgets, cluster2, BMIKE fused budgets and fallback. Cached diagnostics do not require new E/G/L runs. The six generated SAE plots support the text; they are not six additional figures in the active paper.

The audit leaves these explicit qualifications, rather than scheduling exploratory work:

- **Document versions:** the supplied main PDFs differ, and the bundled supplement PDF predates its LaTeX. Its cross-model table still has blank cells now filled in the source; its value table contains obsolete rows. For example, PDF joint-QP E/G/L=.964/.960/.902 matches the earlier NLL-only n=50 record, whereas current LaTeX specifies NLL+KL at n=200 with .958/.947/.863. The excluded NLL-only objective is not restored to match an old PDF.
- **Historical evidence:** configured edit layers are reproduced, but their original selection process is not fully recoverable; same-category firing ranges are illustrative notes, not a labeled cohort. The claimed large-scale Euclidean table is absent from the included appendix. Completed max-min runs do not create that missing manuscript table.
- **Protocol distinctions:** half-protection overlap and raw/stripped scoring, BMIKE's historical five-value-language comparison, legacy KL indexing, and calibration predictor/realization differences remain separately documented. Existing execution does not erase these distinctions.
- **Internal text consistency:** the full-grid claim that G differs from E by at most .01 for n<=200 fails its EN-protected n=50 row (.916/.900). Uniform n=200 G is printed .957 in the full grid and .958 in the value table; historical raw .9575 requires consistent rounding. The phrase “halves” the weak-fact fraction does not match the stated 47-to-10 change. These are manuscript issues, not grounds for altering run outputs.
- **Excluded material:** unused leak/budget-frontier figure files and the S12 editing experiment are not public reproduction requirements. Retained token-firing diagnostics do not establish a matched-pin-count, position-only causal editing comparison; that stronger manuscript wording remains qualified.

No source paper or historical result was modified, and this audit launched no experiment. Final publication-file selection and interpretation of the recorded differences remain with the authors.

## Known historical issues and remaining scope

- Three historical competing-method n=50 rows were slices of n=200 evaluations rather than new n=50 edits; they are not valid same-scale references.
- Positional half-held-out neighborhoods contain repeated prompt text across halves. All four n=50/200/500/1000 runs passed metric, exact protection-position, and nested-input checks; the generated `half-protection-four-scales-summary.csv` separates all-neighbor stripped-string locality from last-five raw-string locality. Fresh-neighborhood generation and its evaluation entry point are implemented; all 4000 facts' generated prompts match the historical caches and seven n=2 GPU checks passed, with all 17 defined paper-grid evaluations verified, including both n=1000 jobs. Its disjointness is local prompt-string disjointness, not global entity disjointness; undersized groups and the historical empty-group score of 1 are retained.
- The supplied PDFs are different versions. LaTeX is the provisional implementation specification pending final publication-version confirmation.
- Scheduled editing grids, the nine supplementary controls, cached geometry, anchor/KL/calibration and public SAE/alpha plotting are verified as described above. This is not a claim to reproduce every retained asset from every paper version: the historical ten-neighbor leak histogram uses different sampling and raw-edit all-position references from the four-neighbor subject probe, and an unreferenced greedy-budget frontier is not the measured top-score-budget grid. Neither is silently substituted.
- KL's legacy distribution indexing and left-padding subject lookup, the historical single-pair versus stated joint candidate prediction, and calibration predictor-versus-realization definitions remain explicitly separated. New numerical differences are recorded for author judgment.
- Covariance reconstruction and downstream integration are verified for all four models in the reference environment; environment acceptance is complete. Supplementary public-wheel runtime checks passed, and the recorded metadata warning is not a release gate. Half-fallback, its subgroup comparisons and max-min n=1000 are verified. The coverage audit is complete with the qualifications above; final publication-file selection and author/citation/license confirmation remain outstanding. No commit, push or publication has been performed.
- The final source audit found historical Qwen3-8B tracing records for 53 English, 100 Chinese and 100 Japanese accepted facts, plus 50 English facts each for Qwen2.5 and Mistral. Their broad half-peak windows do not uniquely specify the fixed five-layer profiles; original seeds/accepted IDs are incomplete, and a Qwen3-14B tracing artifact was not located. Configured-layer replication is not a claim to have recovered that selection process.
- The related-work assertion that an Euclidean analogue is tabulated at large scale is not backed by a corresponding table in the supplied appendix. Historical S89 n=1000 measures E/G/L=.9316/.9119/.5014; the actual construction uses metric-preconditioned keys, 50 coefficient iterations and natural L2 norm matching. The new joint n=1000 run measured .9394/.9198/.48246 in 4058.36 seconds, with exact weight restoration, unchanged preparation identities and 5000 finite float32 key columns checked. The actual report CLI validated its recorded metrics. This supports the implemented construction, not an unqualified collapse verdict; `claim-v1-maxmin-n1000-verified.json` binds evidence and limitations.
- The .12–.33 same-category firing range comes from illustrative semantic examples in historical notes. S15 inspects five facts, three languages and three neighbors each at layer 10 using absolute top-token firing; it does not define a machine-labeled same-category cohort. Existing first-four-prompt subject diagnostics use different sampling and aggregation. These evidence distinctions are recorded in `remaining_claim_evidence_20261017.json`, not silently converted into new experimental claims.
- Historical cached tensor identities and original context sampling cannot be inferred merely from filenames.

`source_provenance.json` records the source files, selected functions, and source hashes used in the migration. `src/slea/vendor/LICENSE` preserves the supplied EasyEdit license text; `THIRD_PARTY_NOTICES` explains its limited scope.

## Citation and license

Paper title: *One Edit for All Languages: Locality-Preserving Multilingual Knowledge Editing*.

Author list, year/venue, public identifiers, and a finalized BibTeX/CFF entry await author confirmation. The project-wide license is intentionally unset pending confirmation. Do not infer redistribution permission for the whole project from a third-party license file, and do not publish this checkout until these matters and the release checks are resolved.
