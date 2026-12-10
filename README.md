# SLEA

**SLEA: Shared Locality-Preserving Editing for All Languages**

SLEA (**Shared Locality-Preserving Editing for All Languages**) edits a fact across languages through a shared key and target value, with targeted protection of neighboring token representations. This repository contains the research implementation, evaluation entry points, and configurations for the paper's experiments.

[Installation](#installation) · [Quick start](#quick-start) · [Experiments](#experiments) · [Results](#results) · [Documentation](#documentation)

## Overview

Multilingual editing must balance changing the requested fact in every language against preserving unrelated knowledge. SLEA combines three components:

1. **Shared key.** A max-min language-firing quadratic program combines the language-specific keys. The shared key has unit norm in the covariance-derived metric.
2. **Shared target value.** A single offset is optimized per fact with uniformly averaged multilingual NLL and reverse-KL losses, using the English hidden state as the anchor.
3. **Locality protection.** Neighbor token positions are selected by their firing on the shared key. Their keys enter the joint least-squares write as zero-residual protection pairs.

Each fact contributes one nonzero edit target per edited layer, rather than one per language; protection adds separate zero-residual pairs. The implementation also includes EN-Key, PL-Key, AlphaEdit variants, and the paper's supporting comparisons. See [experimental protocols](docs/experiments.md#default-protocol) for their precise definitions.

## Installation

The recorded experiments use **Python 3.12.3, Linux ARM64, NVIDIA GB200, and NVIDIA Torch 2.11.0 / CUDA 13.0**. Non-Torch dependencies are pinned in [requirements-tested.txt](requirements-tested.txt). This is the verified reference environment, not a claim of validation on every platform.

In an activated environment **outside this checkout**, with the compatible CUDA-enabled Torch build already installed:

```bash
uv pip install --python "$VIRTUAL_ENV/bin/python" -r requirements-tested.txt
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-build-isolation --no-deps -e .
```

See [environment setup](docs/getting-started.md#environment) for creating that environment and supplying a Torch wheel. A full EasyEdit installation is not required.

## Quick start

Run commands from the repository root. First prepare local **model/tokenizer, dataset, and covariance** assets, then follow [path configuration](docs/getting-started.md#configure-paths) to define `SLEA_PATHS_FILE` and `SLEA_OUTPUT_ROOT`. Assets, caches, environments, and run outputs remain outside this repository; the runner does not download them. SAE weights are not needed for ordinary editing.

Edit and evaluate two facts on Qwen3-8B-Base:

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 2 --arm slea --run-id smoke-n2
python -m slea.report "$SLEA_OUTPUT_ROOT/smoke-n2/result.json"
```

This fits the shared values, constructs and applies the edit, evaluates it, restores the original in-memory weights, and saves `manifest.json` and `result.json`. It does not overwrite the base checkpoint. **Two facts still require loading the full model.** Use a new run ID each time: existing run directories cannot be overwritten.

For a 50-fact run and a full-precision CSV:

```bash
python -m slea.run --config configs/qwen3_8b_n50.yaml \
  --paths "$SLEA_PATHS_FILE" --n 50 --arm slea --run-id slea-n50
python -m slea.report "$SLEA_OUTPUT_ROOT/slea-n50/result.json" \
  --full-precision --output "$SLEA_OUTPUT_ROOT/slea-n50-summary.csv"
```

The complete [getting-started guide](docs/getting-started.md) covers asset formats, environment variables, output files, and covariance preparation.

## Experiments

### Models and benchmarks

| Model profile | Edit layers | Multi-CounterFact paper scales |
|---|---|---|
| [Qwen3-8B-Base](configs/qwen3_8b_n50.yaml) | 7–11 | 50, 200, 500, 1000 |
| [Qwen2.5-7B](configs/qwen25_7b.yaml) | 4–8 | 200, 500, 1000 |
| [Mistral-7B-v0.3](configs/mistral_7b.yaml) | 4–8 | 200, 500 |
| [Qwen3-14B-Base](configs/qwen3_14b.yaml) | 9–13 | 50, 200, 500, 1000 |

The main benchmark uses **English, Chinese, French, Japanese, and German**. Qwen3-8B also has [BMIKE15](configs/bmike15_qwen3_8b.yaml) and [MLaKE](configs/mlake_qwen3_8b.yaml) profiles. MLaKE uses native QA evaluation and has no paraphrase generality score; its metrics are not interchangeable with Multi-CounterFact.

### Reproduce and analyze

- [Main comparisons and shared preparation](docs/experiments.md#main-comparisons): SLEA, EN-Key, and PL-Key; use `--n` to select a joint editing scale.
- [Baselines and ablations](docs/experiments.md#baselines-and-ablations): protection variants, AlphaEdit, merging, budgets, and value objectives.
- [Cross-benchmark experiments](docs/experiments.md#cross-benchmark-experiments): BMIKE15 and MLaKE input formats and protocols.
- [Statistics and figures](docs/analysis.md#paired-statistics-and-alpha-frontier): paired comparisons and measured alpha-frontier plots.
- [Diagnostics and SAE](docs/analysis.md): cached geometry, calibration, and optional activation capture.
- [Paper coverage](docs/reproducibility.md#paper-to-repository-coverage): table/figure mappings and remaining evidence qualifications.

A scale of 1000 means **one joint 1000-fact edit**, not results combined from smaller edits. Parallelize independent runs, not pieces of that joint edit.

## Results

The following are **recorded new-run results**, generated from the Qwen3-8B-Base three-arm summary at **1000 facts**. They are not copied from the original paper table.

| Method | Efficacy | Generality | Locality |
|---|---:|---:|---:|
| SLEA | 0.809 | 0.780 | 0.827 |
| EN-Key | 0.899 | 0.887 | 0.326 |
| PL-Key | 0.640 | 0.632 | 0.068 |

Scores are means over facts and the five languages, displayed to three decimal places. **Locality measures unchanged greedy next-token predictions, not factual accuracy.** The table shows the efficacy–locality tradeoff rather than dominance on every metric. The [complete four-scale table and provenance](docs/reproducibility.md#main-model-results) distinguish these runs from historical results; numerical differences and protocol qualifications remain documented.

## Documentation

| Guide | Contents |
|---|---|
| [Getting started](docs/getting-started.md) | Environment, external assets, paths, first run, covariance reconstruction |
| [Experiments](docs/experiments.md) | Protocols, scales, model profiles, baselines, ablations, benchmarks |
| [Baseline audit](docs/baseline-audit-20261022.md) | Scope, provenance, and four-scale measurements for merging-style and LangEdit-style adaptations |
| [Analysis](docs/analysis.md) | Result exports, paired statistics, plots, geometry, calibration, SAE |
| [Reproducibility](docs/reproducibility.md) | Recorded results, validation history, paper coverage, known limitations |

### Repository layout

```text
SLEA/
├── configs/                 Model/benchmark profiles and external-path template
├── docs/                    Usage, experiments, analysis, and evidence notes
├── src/slea/                Method implementation and python -m entry points
│   └── vendor/              Selected support functions and their license
├── tests/                   Mathematical, protocol, and boundary checks
├── pyproject.toml           Package metadata and dependencies
├── requirements-tested.txt  Pinned non-Torch reference environment
├── source_provenance.json   Source migration records
└── THIRD_PARTY_NOTICES      Third-party attribution and license scope
```

The main workflow is [run.py](src/slea/run.py); shared-key optimization, value fitting, and layer updates are in [qp.py](src/slea/qp.py), [value_opt.py](src/slea/value_opt.py), and [memit_write.py](src/slea/memit_write.py). [report.py](src/slea/report.py), [stats.py](src/slea/stats.py), and [plot.py](src/slea/plot.py) provide the result-processing entry points.

## Acknowledgments

SLEA builds on the locate-and-edit line of work, including [ROME](https://github.com/kmeng01/rome) and [MEMIT](https://github.com/kmeng01/memit), and includes paper comparisons with [AlphaEdit](https://github.com/jianghoucheng/AlphaEdit). Selected [EasyEdit](https://github.com/zjunlp/EasyEdit) support functions are included with their supplied license. Exact source files, selected symbols, and hashes are recorded in [source_provenance.json](source_provenance.json); see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

## Citation and license

Paper: *SLEA: Shared Locality-Preserving Editing for All Languages*.

Authors: Xiang Liu, Changjiang Gao, Ruoxi Zhou, and Shujian Huang. Accepted at AAAI 2027. The arXiv identifier and finalized BibTeX citation will be added after the preprint is publicly announced. **SLEA project code is licensed under MIT; see [LICENSE](LICENSE).** The [vendored EasyEdit license](src/slea/vendor/LICENSE) applies only to those third-party portions, not the whole repository. Model and dataset licenses are separate.
