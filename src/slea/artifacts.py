import hashlib
import json
import os
from pathlib import Path

from filelock import FileLock
import torch
import yaml


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def guard_write_path(path):
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError(f"Refusing a writable path containing a symbolic link: {path}")
    return path


def write_json(path, value):
    path = guard_write_path(path)
    temporary = guard_write_path(path.with_name(path.name + ".tmp"))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_paths(path):
    path = Path(path).resolve()
    values = yaml.safe_load(path.read_text())
    required = {"model", "dataset", "covariance_dir", "cache_root", "output_root", "read_only_roots"}
    if set(values) != required:
        raise ValueError(f"Path configuration must contain exactly {sorted(required)}")

    def resolve(value):
        expanded = os.path.expandvars(os.path.expanduser(value))
        if "$" in expanded:
            raise ValueError("Unresolved environment variable in path configuration")
        return (path.parent / expanded).resolve()

    resolved = {key: resolve(values[key]) for key in required - {"read_only_roots"}}
    resolved["read_only_roots"] = [resolve(p) for p in values["read_only_roots"]]
    for key in ("model", "dataset", "covariance_dir"):
        if not resolved[key].is_dir():
            raise FileNotFoundError(resolved[key])
    protected = [Path(__file__).resolve().parents[2], *resolved["read_only_roots"],
                 resolved["model"], resolved["dataset"], resolved["covariance_dir"]]
    for key in ("cache_root", "output_root"):
        destination = resolved[key]
        if any(destination.is_relative_to(p) or p.is_relative_to(destination) for p in protected):
            raise ValueError(f"{key} overlaps a protected source or repository directory")
    return resolved


def file_identity(path, identity_cache):
    path = Path(path)
    stat = path.stat()
    stamp = {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
             "ctime_ns": stat.st_ctime_ns}
    key = digest_json(stamp)
    cache = guard_write_path(identity_cache)
    cache.mkdir(parents=True, exist_ok=True)
    stored = guard_write_path(cache / (key + ".json"))
    lock = guard_write_path(str(stored) + ".lock")
    with FileLock(str(lock)):
        if stored.exists():
            return json.loads(stored.read_text())["sha256"]
        digest = sha256_file(path)
        write_json(stored, {**stamp, "sha256": digest})
        return digest


def identify_assets(paths, config):
    hashes = {}
    cache = paths["cache_root"] / "file_identities"
    index = json.loads((paths["model"] / "model.safetensors.index.json").read_text())
    names = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"]
    names += sorted(set(index["weight_map"].values()))
    for name in names:
        path = (paths["model"] / name).resolve()
        if not path.is_relative_to(paths["model"]):
            raise ValueError("Model shard escapes the configured model directory")
        hashes["model/" + name] = file_identity(path, cache)
    if config.get("dataset_format", "multi_counterfact") == "mlake":
        for lang in ("en", "zh", "fr", "ja", "de"):
            name = f"{lang}_qa.json"
            hashes["dataset/" + name] = file_identity(paths["dataset"] / name, cache)
    elif config.get("dataset_format") == "bmike15":
        name = "CounterFact_test_parallel.jsonl"
        hashes["dataset/" + name] = file_identity(paths["dataset"] / name, cache)
    else:
        split = paths["dataset"] / "test"
        state = json.loads((split / "state.json").read_text())
        for name in ["state.json", "dataset_info.json", *[x["filename"] for x in state["_data_files"]]]:
            path = (split / name).resolve()
            if not path.is_relative_to(split):
                raise ValueError("Dataset shard escapes the configured test directory")
            hashes["dataset/test/" + name] = file_identity(path, cache)
    for layer in config["layers"]:
        name = config["rewrite_module_tmp"].format(layer) + f"_float32_mom2_{config['mom2_n_samples']}.npz"
        hashes["covariance/" + name] = file_identity(paths["covariance_dir"] / name, cache)
    return hashes


def code_identity():
    root = Path(__file__).resolve().parent
    return digest_json({str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*.py"))})


class Cache:
    def __init__(self, root, identity):
        self.identity = identity
        self.directory = guard_write_path(Path(root) / digest_json(identity))
        self.directory.mkdir(parents=True, exist_ok=True)
        self.events = []

    def get(self, name, builder):
        path = guard_write_path(self.directory / f"{name}.pt")
        lock = guard_write_path(str(path) + ".lock")
        with FileLock(str(lock)):
            if path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=True)
                if saved["identity"] != self.identity:
                    raise ValueError(f"Cache identity mismatch: {name}")
                self.events.append({"name": name, "status": "reused", "path": str(path),
                                    "sha256": file_identity(path, self.directory.parent / "file_identities"),
                                    "artifact_identity_sha256": digest_json(self.identity)})
                return saved["value"]
            value = builder()
            temporary = guard_write_path(path.with_name(path.name + ".tmp"))
            torch.save({"identity": self.identity, "value": value}, temporary)
            temporary.replace(path)
            self.events.append({"name": name, "status": "built", "path": str(path),
                                "sha256": file_identity(path, self.directory.parent / "file_identities"),
                                "artifact_identity_sha256": digest_json(self.identity)})
            return value
