# Getting started

[Home](../README.md) · [Experiments](experiments.md) · [Analysis](analysis.md) · [Reproducibility](reproducibility.md)

This guide takes you from a prepared local environment and assets to an edit and a result report. All commands assume the repository root as the working directory.

## Environment

The verified reference environment is Python 3.12.3 on Linux ARM64, NVIDIA GB200, driver 580.95.05, and the NVIDIA Torch 2.11.0 / CUDA 13.0 build used for the recorded experiments. [requirements-tested.txt](../requirements-tested.txt) pins the non-Torch dependencies, including Transformers 4.57.3. The package declares Python 3.10+, but that does not mean every permitted version or platform was validated.

The setup below uses `uv`. Choose an environment location outside the checkout and supply a compatible CUDA-enabled Torch wheel. The placeholder wheel path must be replaced with an existing file; a default package-index wheel is not assumed to match the reference host.

```bash
export SLEA_ENV="$HOME/slea-work/env"
export SLEA_TORCH_WHEEL="/path/to/compatible-torch.whl"
mkdir -p "$(dirname "$SLEA_ENV")"
uv venv --python 3.12 "$SLEA_ENV"
uv pip install --python "$SLEA_ENV/bin/python" "$SLEA_TORCH_WHEEL"
uv pip install --python "$SLEA_ENV/bin/python" -r requirements-tested.txt
uv pip install --python "$SLEA_ENV/bin/python" --no-build-isolation --no-deps -e .
source "$SLEA_ENV/bin/activate"
```

The original validation wheel was an offline snapshot of the host's NVIDIA distribution, installed in a fresh environment without system site-packages. Preserve any native-library environment required by that distribution. A separate public-wheel environment was also exercised; its runtime observations and the cuSPARSELt metadata warning are documented under [environment validation](reproducibility.md#environment-validation), not additional acceptance requirements for arbitrary machines.

The tested dependency file includes analysis and development packages. [pyproject.toml](../pyproject.toml) also declares `analysis` and `test` extras for other installations; its dependency ranges are not a claim that every allowed combination was tested. No full EasyEdit installation is required.

## Required local assets

For the default Qwen3-8B-Base profile, prepare these inputs outside the checkout:

| Input | Expected content |
|---|---|
| Model and tokenizer | `Qwen/Qwen3-8B-Base`, reference revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`; local configuration, tokenizer, shard index, and model shards |
| Dataset | Saved `KazeJiang/Multi-CounterFact`, revision `7b36c28fccb2be4fba4a305a21db7b4618d52038`; the configured directory contains `test/state.json`, `test/dataset_info.json`, and the referenced Arrow shard |
| Second moments | Five files named `model.layers.{7..11}.mlp.down_proj_float32_mom2_100000.npz` |

The covariance NPZ files must contain `mom2.count`, `mom2.mom2`, and `sample_size`. The loader reconstructs the uncentered second moment as **sum/count**, not a covariance centered around a mean. If you do not already have these assets, use the explicit [covariance reconstruction](#covariance-reconstruction) workflow; the editing command will not generate them implicitly.

Each other model needs its own checkpoint/tokenizer and layer-specific covariance files. [Cross-benchmark instructions](experiments.md#cross-benchmark-experiments) describe BMIKE15 and MLaKE data formats.

**SAE weights are not required for ordinary editing, evaluation, or the three-arm comparison.** They are needed only for the optional [SAE capture](analysis.md#sae-capture) workflow. Model, dataset, and processed-data redistribution terms are separate from this project's code license; these assets are not included in the repository.

## Configure paths

The input directories, reusable cache, and result root are independent. For example:

```text
workspace/
├── SLEA/                   This checkout
├── assets/                 Existing model, dataset, and covariance inputs
└── slea-work/
    ├── env/                Python environment
    ├── paths.yaml          Machine-local configuration
    ├── cache/              Generated preparation and framework caches
    └── runs/               Experiment manifests and results
```

Choose paths suitable for your machine. The `/path/to/...` values below are placeholders for existing input directories; replace them before running. Keep the writable work directory outside the checkout and outside every protected input tree.

```bash
export SLEA_MODEL="/path/to/Qwen3-8B-Base"
export SLEA_DATASET="/path/to/Multi-CounterFact"
export SLEA_COVARIANCE_DIR="/path/to/qwen3-8b-covariance"
export SLEA_CACHE_ROOT="$HOME/slea-work/cache"
export SLEA_OUTPUT_ROOT="$HOME/slea-work/runs"
export SLEA_SOURCE_ROOT="$PWD"
export SLEA_PATHS_FILE="$HOME/slea-work/paths.yaml"
mkdir -p "$(dirname "$SLEA_PATHS_FILE")"
cp -n configs/paths.example.yaml "$SLEA_PATHS_FILE"
```

This copies the template only if the destination does not already exist. Inspect an existing configuration rather than assuming it was replaced. The template contains:

```yaml
model: ${SLEA_MODEL}
dataset: ${SLEA_DATASET}
covariance_dir: ${SLEA_COVARIANCE_DIR}
cache_root: ${SLEA_CACHE_ROOT}
output_root: ${SLEA_OUTPUT_ROOT}
read_only_roots:
  - ${SLEA_SOURCE_ROOT}
```

All six template variables must be defined. `SLEA_PATHS_FILE` is the separate filename passed to the CLI. Here `SLEA_SOURCE_ROOT` protects the current checkout; add any other original source/asset trees to `read_only_roots` in the external copy. Alternatively, replace the placeholders with local paths in that copy. Relative paths are resolved relative to the configuration file, not the shell's working directory.

The runner requires exactly these six configuration fields. It rejects cache/output roots that overlap protected sources, the checkout, or model/dataset/covariance inputs. Writable paths must not contain symlinks. Model access is local-only: there are no implicit model/data downloads or writes to supplied inputs. Asset SHA256 identities and preparation parameters are checked before caches are reused.

## First edit and report

With the environment activated and the path variables set, start with two facts:

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 2 --arm slea --run-id smoke-n2
python -m slea.report "$SLEA_OUTPUT_ROOT/smoke-n2/result.json"
```

This is a small editing workload, **not a small model**: it still loads the full checkpoint. The command optimizes shared values, captures keys/neighbors, records pre-edit predictions, applies a joint edit, evaluates it, and restores the original in-memory weights. It does not train the base model or save an edited checkpoint over it.

A completed editing run writes:

| File | Purpose |
|---|---|
| `manifest.json` | Status, configuration, asset/source identities, environment, selected facts, timings, cache provenance, restoration status |
| `contexts.json` | Exact sampled key contexts |
| `protection.json` | Selected token positions for SLEA |
| `result.json` | Measured per-fact/per-language values and per-prompt evidence, written after evaluation finishes |

The report reads both `result.json` and its sibling `manifest.json`, checks completion and restored weights, and reconstructs aggregates from recorded evidence. Save a full-precision CSV with a **new** filename under the external run root:

```bash
python -m slea.report "$SLEA_OUTPUT_ROOT/smoke-n2/result.json" \
  --full-precision --output "$SLEA_OUTPUT_ROOT/smoke-n2-summary.csv"
```

Run IDs and report output filenames cannot be reused. A `--prepare-only` run is not an evaluated result and does not provide a result file to report. An interrupted editing run has no resumable edited-weight or partial-evaluation checkpoint: restart with a new run ID, optionally reusing compatible pre-edit artifacts. Do not merge partial attempts into successful measurements.

Next, follow [main comparisons](experiments.md#main-comparisons) to prepare 50 facts and compare SLEA, EN-Key, and PL-Key. Preparation for two facts cannot be reused as preparation for 50 facts.

## Covariance reconstruction

This is an optional, explicit **GPU collection workload**, not part of the two-fact quick start. It collects uncentered second moments from a local English Wikipedia snapshot and performs no downloads.

Supply `SLEA_CORPUS_MANIFEST`, an external JSON file containing:

- `repo_id`: `wikimedia/wikipedia`.
- `config`: `20231101.en`.
- `revision`: a fixed 40-character dataset revision.
- `num_examples`: the total number of documents.
- `files`: shards in lexicographic order, each with `path` and `sha256`. An optional `local_path` overrides its location; otherwise `path` is relative to the manifest.

The collector verifies checksums, schema, and total rows before sampling. The validation corpus contains 6407814 documents at revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. The original covariance files do not authenticate their corpus revision, so matching row counts do not establish historical corpus identity.

Choose a separate writable covariance cache outside the checkout and all input trees:

```bash
export SLEA_CORPUS_MANIFEST="/path/to/wikipedia-manifest.json"
export SLEA_COVARIANCE_CACHE="$HOME/slea-work/covariance-cache"
python -m slea.covariance --model "$SLEA_MODEL" \
  --corpus-manifest "$SLEA_CORPUS_MANIFEST" --cache-root "$SLEA_COVARIANCE_CACHE" \
  --layers 7 8 9 10 11 --sample-size 128 --output "$SLEA_OUTPUT_ROOT/covariance-smoke"
python -m slea.covariance --model "$SLEA_MODEL" \
  --corpus-manifest "$SLEA_CORPUS_MANIFEST" --cache-root "$SLEA_COVARIANCE_CACHE" \
  --layers 7 8 9 10 11 --sample-size 100000 --output "$SLEA_OUTPUT_ROOT/covariance-full"
```

Use each model profile's own layer list. The 128-document run checks the collection pipeline; **it is not a substitute for the 100000-document assets required by the editing profiles**.

### Collection protocol

- Select documents with Python `random.Random(1).shuffle` over all row indices, then take the first 100000: not the first Wikipedia articles and not a shuffled token stream.
- Retain default tokenizer special tokens, 4096-token document truncation, 100-document groups sorted by length, and a 12288 padded-token subbatch budget.
- Use zero right padding and explicit position IDs. BF16 forwards capture MLP down-projection inputs; valid token rows accumulate `X.T @ X` in FP32.
- Multiple requested layers share a forward stopped at the highest layer without changing each layer's accumulation order.
- Store the accumulated sum and actual valid-token count in NPZ, not an already normalized moment or a division by document count.

All four profiles have recorded 128-document reference checks, full collections, and separate two-fact downstream checks. Their measured differences and resource use are retained under [covariance validation](reproducibility.md#covariance-validation). Existing paper-scale editing results still use their original covariance assets.

### Resume a collection

For an interrupted covariance collection, repeat its command with `--resume` and the **same output directory**. Checkpoints preserve moments every 100 groups (10000 documents); work after the last checkpoint is recomputed. Source, corpus, model, environment, and numerical settings must match, and an exclusive lock prevents concurrent writers. Completed runs cannot be resumed or overwritten.

This resume feature belongs to `slea.covariance`, **not** `slea.run`. Assign new full covariance output to an external editing path configuration only after checking its manifest and validation records.
