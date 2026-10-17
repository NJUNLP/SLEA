import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time

from filelock import FileLock
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .artifacts import Cache, code_identity, digest_json, file_identity, guard_write_path, sha256_file, write_json
from .pipeline import load_model
from .vendor import nethook


class TokenizedDataset(Dataset):
    def __init__(self, text_dataset, tokenizer=None, maxlen=None, field="text"):
        self.text_dataset = text_dataset
        self.field = field
        self.tokenizer = tokenizer
        self.maxlen = maxlen
        if hasattr(text_dataset, "info"):
            self.info = text_dataset.info

    def __len__(self):
        return len(self.text_dataset)

    def __getitem__(self, i):
        text = self.text_dataset[i]
        if self.field is not None:
            text = text[self.field]
        token_list = self.tokenizer.encode(text, truncation=True, max_length=self.maxlen)
        position_ids = list(range(len(token_list)))
        attention_mask = [1] * len(token_list)
        return dict(input_ids=torch.tensor(token_list), position_ids=torch.tensor(position_ids),
                    attention_mask=torch.tensor(attention_mask))


def make_padded_batch(items):
    max_len = max(len(d["input_ids"]) for d in items)
    if max_len == 0:
        return {k: torch.zeros((0, 0), dtype=torch.long) for k in items[0]}
    return {k: pad_sequence([d[k] for d in items if len(d["input_ids"])], batch_first=True) for k, v in items[0].items()}


def length_collation(token_size):
    def collate_fn(items):
        items = sorted(items, key=lambda x: -len(x["input_ids"]))
        batches, batch, batch_width = [], [], 0
        for item in items:
            item_width = len(item["input_ids"])
            if item_width == 0:
                break
            if batch_width * (len(batch) + 1) > token_size:
                batches.append(make_padded_batch(batch))
                batch, batch_width = [], 0
            if not batch:
                batch_width = item_width
            batch.append(item)
        if len(batch):
            batches.append(make_padded_batch(batch))
        return batches
    return collate_fn


def flatten_masked_batch(data, mask):
    flat_data = data.view(-1, data.size(-1))
    attended_tokens = mask.to(data.device).view(-1).nonzero()[:, 0]
    return flat_data[attended_tokens]


class SecondMoment:
    def __init__(self):
        self.count = 0
        self.mom2 = None

    def add(self, values):
        if len(values) == 0:
            return
        if self.count == 0:
            self.mom2 = values.new_zeros(values.shape[1], values.shape[1])
        self.count += values.shape[0]
        self.mom2 += values.t().mm(values)

    def state_dict(self):
        return {"constructor": "slea.covariance.SecondMoment()", "count": self.count, "mom2": self.mom2.cpu().numpy()}


def sample_indices(total, size):
    if size < 1 or size > total:
        raise ValueError("Sample size must be between one and the corpus row count")
    indices = list(range(total))
    random.Random(1).shuffle(indices)
    return indices[:size]


def corpus_files(manifest_path, cache_root):
    manifest = json.loads(manifest_path.read_text())
    if (manifest["repo_id"] != "wikimedia/wikipedia" or manifest["config"] != "20231101.en"
            or not isinstance(manifest["revision"], str) or len(manifest["revision"]) != 40):
        raise ValueError("Expected a pinned English Wikipedia 20231101.en manifest")
    files, total = [], 0
    paths = [item["path"] for item in manifest["files"]]
    if paths != sorted(set(paths)) or not paths:
        raise ValueError("Corpus shards must have unique lexicographically ordered paths")
    for item in manifest["files"]:
        path = Path(item["local_path"]) if "local_path" in item else manifest_path.parent / item["path"]
        if file_identity(path, cache_root / "file_identities") != item["sha256"]:
            raise ValueError("Corpus shard differs from its declared checksum")
        parquet = pq.ParquetFile(path)
        if not {"text", "id"}.issubset(parquet.schema_arrow.names):
            raise ValueError("Wikipedia shards must contain text and document IDs")
        files.append({"path": str(path.resolve()), "sha256": item["sha256"], "rows": parquet.metadata.num_rows,
                      "row_offset": total})
        total += parquet.metadata.num_rows
    if total != manifest["num_examples"]:
        raise ValueError("Corpus row count differs from its manifest")
    return manifest, files


def read_selected_documents(files, indices):
    selected = np.sort(np.array(indices, dtype=np.int64))
    documents = {}
    for record in files:
        start, stop = record["row_offset"], record["row_offset"] + record["rows"]
        lo, hi = np.searchsorted(selected, [start, stop])
        if lo == hi:
            continue
        parquet = pq.ParquetFile(record["path"])
        offset = start
        for group in range(parquet.num_row_groups):
            end = offset + parquet.metadata.row_group(group).num_rows
            lo, hi = np.searchsorted(selected, [offset, end])
            if lo != hi:
                chosen = selected[lo:hi]
                rows = parquet.read_row_group(group, columns=["id", "text"]).take(pa.array(chosen - offset)).to_pylist()
                for index, row in zip(chosen.tolist(), rows):
                    if not isinstance(row["text"], str) or not isinstance(row["id"], str):
                        raise ValueError("Wikipedia document text and ID must be strings")
                    documents[index] = {"source_index": index, "id": row["id"], "text": row["text"]}
            offset = end
    return [documents[index] for index in indices]


def prepare_documents(manifest_path, size, cache_root):
    corpus, files = corpus_files(manifest_path, cache_root)
    indices = sample_indices(corpus["num_examples"], size)
    identity = {"kind": "covariance_document_sample", "repo_id": corpus["repo_id"], "revision": corpus["revision"],
                "config": corpus["config"], "num_examples": corpus["num_examples"],
                "files": [{"sha256": f["sha256"], "rows": f["rows"]} for f in files],
                "sample_size": size, "seed": 1, "indices_sha256": digest_json(indices), "code_sha256": code_identity()}
    cache = Cache(cache_root / "samples", identity)
    documents = cache.get("documents", lambda: read_selected_documents(files, indices))
    if [row["source_index"] for row in documents] != indices:
        raise ValueError("Recorded document sample does not match the selected indices")
    return documents, {"identity": identity, "cache_event": cache.events[-1], "files": files,
                       "selected_documents_sha256": digest_json(documents)}


def model_assets(directory, cache_root):
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    names = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"]
    names += sorted(set(index["weight_map"].values()))
    assets = {}
    for name in names:
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError("Model shard escapes the model directory")
        assets[name] = file_identity(path, cache_root / "file_identities")
    return assets


@torch.no_grad()
def collect_batch(model, batch, moments, module_names):
    with nethook.TraceDict(model, layers=module_names, retain_input=True, retain_output=False, stop=True) as traces:
        model(**batch)
    for name in module_names:
        features = flatten_masked_batch(traces[name].input, batch["attention_mask"]).float()
        moments[name].add(features)


def save_moment(path, moment, sample_size):
    if moment.count <= 0 or moment.mom2 is None or not torch.isfinite(moment.mom2).all():
        raise ValueError("Cannot save an empty or nonfinite second moment")
    path = guard_write_path(path)
    if path.exists():
        raise FileExistsError(path)
    state = {"mom2." + key: value for key, value in moment.state_dict().items()}
    state["sample_size"] = sample_size
    temporary = guard_write_path(path.with_suffix(".tmp"))
    with temporary.open("wb") as stream:
        np.savez(stream, **state)
    with np.load(temporary, allow_pickle=False) as saved:
        if (int(saved["mom2.count"]) != moment.count or int(saved["sample_size"]) != sample_size
                or not np.array_equal(saved["mom2.mom2"], state["mom2.mom2"])):
            raise ValueError("Second-moment serialization differs")
    temporary.replace(path)
    return {"filename": path.name, "sha256": sha256_file(path), "tokens": moment.count,
            "shape": list(moment.mom2.shape), "dtype": str(moment.mom2.dtype)}


def save_checkpoint(path, identity, groups, batches, tokens, moments):
    temporary = guard_write_path(path.with_suffix(".tmp"))
    torch.save({"identity": identity, "groups": groups, "batches": batches, "tokens": tokens,
                "moments": {name: {"count": moment.count, "mom2": moment.mom2} for name, moment in moments.items()}}, temporary)
    temporary.replace(guard_write_path(path))


def restore_checkpoint(path, identity, moments, device, sample_size):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["identity"] != identity or set(saved["moments"]) != set(moments):
        raise ValueError("Checkpoint identity differs from this run")
    if (not isinstance(saved["groups"], int) or not 0 < saved["groups"] <= (sample_size + 99) // 100
            or saved["batches"] < 1 or saved["tokens"] < 1):
        raise ValueError("Invalid checkpoint progress")
    for name, moment in moments.items():
        recorded = saved["moments"][name]
        matrix = recorded["mom2"]
        if (recorded["count"] != saved["tokens"] or matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
                or matrix.dtype != torch.float32 or not torch.isfinite(matrix).all()):
            raise ValueError("Invalid checkpoint moment")
        moment.count, moment.mom2 = recorded["count"], matrix
    return saved["groups"], saved["batches"], saved["tokens"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--sample-size", type=int, default=100000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 0 or args.sample_size < 1 or args.layers != sorted(set(args.layers)) or args.layers[0] < 0:
        parser.error("Invalid workers, sample size, or ordered unique layers")
    output, cache_root = guard_write_path(args.output).resolve(), guard_write_path(args.cache_root).resolve()
    protected = [Path(__file__).resolve().parents[2], args.model.resolve(), args.corpus_manifest.resolve().parent]
    corpus = json.loads(args.corpus_manifest.read_text())
    protected += [Path(item["local_path"]).resolve().parent if "local_path" in item else args.corpus_manifest.resolve().parent / Path(item["path"]).parent
                  for item in corpus["files"]]
    for destination in (output, cache_root):
        if any(destination.is_relative_to(root) or root.is_relative_to(destination) for root in protected):
            raise ValueError("Covariance output/cache overlaps repository or protected inputs")
    if output == cache_root or cache_root.is_relative_to(output):
        raise ValueError("Keep the reusable corpus cache outside the run directory")
    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
    elif not output.is_dir():
        raise FileNotFoundError(output)
    cache_root.mkdir(parents=True, exist_ok=True)
    for variable, name in {"HF_HOME": "huggingface", "TORCH_HOME": "torch", "TRITON_CACHE_DIR": "triton", "CUDA_CACHE_PATH": "cuda"}.items():
        os.environ[variable] = str(guard_write_path(cache_root / name))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    started = time.monotonic()
    manifest_path, checkpoint = output / "manifest.json", output / "checkpoint.pt"
    lock = FileLock(str(guard_write_path(output / ".run.lock")))
    lock.acquire(timeout=0)
    old = json.loads(manifest_path.read_text()) if args.resume else None
    if old and old["status"] == "completed":
        lock.release()
        raise ValueError("A completed covariance run cannot be resumed")
    manifest = {"status": "preparing", "origin": "new_covariance_collection", "started_utc": datetime.now(timezone.utc).isoformat(),
                "code_sha256": code_identity(), "sample_size": args.sample_size, "layers": args.layers,
                "environment": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy", "pyarrow")},
                "device": args.device, "workers": args.workers, "model_directory": str(args.model.resolve()),
                "model_parameters_modified": False, "previous_attempt": old}
    if not args.resume:
        write_json(manifest_path, manifest)
    try:
        documents, evidence = prepare_documents(args.corpus_manifest, args.sample_size, cache_root)
        assets = model_assets(args.model, cache_root)
        runtime = {"cuda": torch.version.cuda, "device_type": torch.device(args.device).type,
                   "matmul_precision": torch.get_float32_matmul_precision(), "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                   "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
        identity = {"code_sha256": code_identity(), "sample": evidence["identity"], "model_assets": assets,
                    "layers": args.layers, "environment": manifest["environment"], "runtime": runtime}
        if old and old.get("identity") != identity:
            raise ValueError("Resume source, corpus, model or environment differs")
        model, tokenizer = load_model(args.model, args.device)
        if model.config.model_type not in {"qwen2", "qwen3", "mistral"} or args.layers[-1] >= model.config.num_hidden_layers:
            raise ValueError("Expected supported Qwen/Mistral model layers")
        if old and old.get("attention_implementation") != model.config._attn_implementation:
            raise ValueError("Resume attention implementation differs")
        manifest.update(identity=identity, sample=evidence, model_assets=assets, status="loading_model")
        write_json(manifest_path, manifest)
        maxlen = 4096
        if model.config.model_type == "mistral" and getattr(model.config, "sliding_window", None):
            maxlen = model.config.sliding_window
        modules = [f"model.layers.{layer}.mlp.down_proj" for layer in args.layers]
        moments = {name: SecondMoment() for name in modules}
        completed_groups, batches, tokens = 0, 0, 0
        if args.resume and checkpoint.exists():
            completed_groups, batches, tokens = restore_checkpoint(checkpoint, identity, moments, args.device, args.sample_size)
        dataset = TokenizedDataset(documents[completed_groups * 100:], tokenizer, maxlen=maxlen)
        loader = DataLoader(dataset, batch_size=100, shuffle=False, collate_fn=length_collation(maxlen * 3),
                            num_workers=args.workers, pin_memory=torch.device(args.device).type == "cuda")
        manifest.update(status="collecting", protocol={"corpus": "wikimedia/wikipedia 20231101.en train",
                        "sampling": "random.Random(1).shuffle(all row indices), then first sample_size",
                        "max_length": maxlen, "outer_batch_documents": 100, "subbatch_padded_token_budget": maxlen * 3,
                        "padding": "right, zero IDs and masks; explicit position_ids", "tokenizer_special_tokens": "encode default",
                        "forward_dtype": "bfloat16", "accumulation_dtype": "float32", "statistic": "sum X.T @ X; divide by valid-token count",
                        "capture": "down_proj input; one shared forward stops at highest requested layer",
                        "checkpoint": "every 100 completed document groups, preserving accumulation state"},
                        cuda=torch.version.cuda, matmul_precision=torch.get_float32_matmul_precision(),
                        allow_tf32=torch.backends.cuda.matmul.allow_tf32, attention_implementation=model.config._attn_implementation)
        write_json(manifest_path, manifest)
        for group_number, group in enumerate(loader, start=completed_groups + 1):
            for cpu_batch in group:
                batch = {name: value.to(args.device) for name, value in cpu_batch.items()}
                count = int(batch["attention_mask"].sum())
                collect_batch(model, batch, moments, modules)
                batches += 1
                tokens += count
            completed_groups = group_number
            print(json.dumps({"documents": min(group_number * 100, args.sample_size), "total_documents": args.sample_size,
                              "tokens": tokens, "batches": batches, "seconds": time.monotonic() - started}), flush=True)
            if group_number % 100 == 0:
                save_checkpoint(checkpoint, identity, group_number, batches, tokens, moments)
        if any(moment.count != tokens for moment in moments.values()) or tokens == 0:
            raise ValueError("Layer token counts do not agree with the attended corpus tokens")
        outputs = []
        for name, moment in moments.items():
            path = output / f"{name}_float32_mom2_{args.sample_size}.npz"
            if args.resume and path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    if (int(saved["sample_size"]) != args.sample_size or int(saved["mom2.count"]) != tokens
                            or not np.array_equal(saved["mom2.mom2"], moment.mom2.cpu().numpy())):
                        raise ValueError("Previously written covariance differs from resumed state")
                outputs.append({"filename": path.name, "sha256": sha256_file(path), "tokens": tokens,
                                "shape": list(moment.mom2.shape), "dtype": str(moment.mom2.dtype)})
            else:
                outputs.append(save_moment(path, moment, args.sample_size))
        manifest.update(status="completed", outputs=outputs, tokens=tokens, batches=batches, groups=completed_groups,
                        selected_document_count=len(documents), seconds=time.monotonic() - started,
                        max_gpu_memory_bytes=torch.cuda.max_memory_allocated(args.device) if torch.device(args.device).type == "cuda" else 0,
                        limitations=["Historical covariance files do not authenticate the original corpus revision or environment.",
                                     "New corpus, source and environment identities are recorded; numerical equality to historical moments is not assumed.",
                                     "No editing, value optimization or E/G/L evaluation is performed."])
        write_json(manifest_path, manifest)
    except BaseException as error:
        manifest.update(status="failed", seconds=time.monotonic() - started, error=type(error).__name__ + ": " + str(error))
        if not old or manifest.get("identity") == old.get("identity"):
            write_json(manifest_path, manifest)
        raise
    finally:
        lock.release()


if __name__ == "__main__":
    main()
