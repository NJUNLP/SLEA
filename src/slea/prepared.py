import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from .artifacts import digest_json, file_identity, guard_write_path, write_json


INPUT_FIELDS = (
    "model_id", "model_revision", "dataset_id", "dataset_revision", "n", "offset", "seed",
    "layers", "fact_token", "v_num_grad_steps", "v_lr", "v_loss_layer", "v_weight_decay",
    "kl_factor", "clamp_norm_factor", "rewrite_module_tmp", "layer_module_tmp",
    "ln_f_module", "lm_head_module", "delta_init_std", "delta_init_seed", "dataset_format",
    "languages", "value_languages", "context_seed",
)
INPUT_DEFAULTS = {"delta_init_std": 0.0, "delta_init_seed": 0, "dataset_format": "multi_counterfact", "context_seed": None,
                  "languages": ["en", "zh", "fr", "ja", "de"], "value_languages": ["en", "zh", "fr", "ja", "de"]}
KINDS = ("contexts", "phase_a", "keys", "neighbors", "pre_predictions")


def check_config(producer, consumer, kind=None):
    for field in INPUT_FIELDS:
        if field == "context_seed" and kind in {"phase_a", "neighbors", "pre_predictions"}:
            continue
        if producer.get(field, INPUT_DEFAULTS.get(field)) != consumer.get(field, INPUT_DEFAULTS.get(field)):
            raise ValueError(f"Prepared-input configuration mismatch: {field}")


def successful_manifest(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["status"] not in {"prepared", "completed"}:
        raise ValueError("Prepared-input producer did not finish successfully")
    if manifest["status"] == "completed" and not manifest.get("weights_restored"):
        raise ValueError("Prepared-input producer did not restore its model")
    return manifest


class PreparedInputs:
    def __init__(self, directory, config, entries, assets, hash_cache, resample_contexts=False):
        self.directory = Path(directory).resolve()
        self.manifest = successful_manifest(self.directory)
        producer = self.manifest
        self.resample_contexts = resample_contexts
        if resample_contexts and config.get("context_seed") is None:
            raise ValueError("Context resampling requires an explicit context seed")
        if producer["assets"] != assets:
            raise ValueError("Prepared inputs belong to different model, data, or covariance assets")
        check_config(producer["config"], config, "phase_a" if resample_contexts else None)
        self.config = config
        self.case_ids = [entry["case_id"] for entry in entries]
        if producer["case_ids"] != self.case_ids:
            raise ValueError("Prepared inputs must use the exact ordered fact set, not an evaluation slice")
        self.entries_hash = digest_json(entries)
        self.records = {event["name"]: event for event in producer["cache_events"] if event["name"] in KINDS}
        if not all(kind in self.records for kind in KINDS):
            raise ValueError("Prepared-input producer is missing required pre-edit artifacts")
        seal_path = self.directory / "prepared_artifacts.json"
        if any("sha256" not in record for record in self.records.values()):
            if not seal_path.exists():
                raise ValueError("Older artifacts require an explicit checksum seal: python -m slea.prepared --seal-run DIR")
            seal = json.loads(seal_path.read_text())
            if seal["manifest_sha256"] != digest_json(producer):
                raise ValueError("Prepared-input checksum seal does not match the producer manifest")
            for kind in KINDS:
                if seal["artifacts"][kind]["path"] != self.records[kind]["path"]:
                    raise ValueError("Prepared-input checksum seal references a different artifact")
                self.records[kind] = {**self.records[kind], **seal["artifacts"][kind]}
        self.paths = {kind: Path(record["path"]) for kind, record in self.records.items()}
        self.hash_cache = hash_cache
        self.events = []

    def get(self, kind):
        if self.resample_contexts and kind in {"contexts", "keys"}:
            raise ValueError("Context resampling must rebuild contexts and edit keys")
        path = self.paths[kind]
        record = self.records[kind]
        checksum = file_identity(path, self.hash_cache)
        if checksum != record["sha256"]:
            raise ValueError(f"Prepared artifact checksum changed: {kind}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        identity = saved["identity"]
        if (digest_json(identity) != record["artifact_identity_sha256"]
                or identity["case_ids"] != self.case_ids or identity["entries_sha256"] != self.entries_hash
                or identity["assets"] != self.manifest["assets"]):
            raise ValueError(f"Prepared artifact does not match its producer manifest: {kind}")
        check_config(identity["config"], self.config, kind)
        self.events.append({"name": kind, "status": "prepared_input_reused", "path": str(path),
                            "sha256": checksum, "artifact_identity_sha256": digest_json(identity),
                            "producer_run": self.manifest["run_id"],
                            "producer_code_sha256": self.manifest["code_sha256"],
                            "artifact_code_sha256": identity["code_sha256"],
                            "digest_origin": record.get("digest_origin", "producer_event")})
        return saved["value"]


def seal_run(directory):
    directory = guard_write_path(directory).resolve()
    if directory.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Run artifacts must be outside the source repository")
    manifest = successful_manifest(directory)
    destination = guard_write_path(directory / "prepared_artifacts.json")
    if destination.exists():
        raise FileExistsError(destination)
    records = {event["name"]: event for event in manifest["cache_events"] if event["name"] in KINDS}
    if set(records) != set(KINDS):
        raise ValueError("Cannot seal incomplete pre-edit artifacts")
    artifacts = {}
    for kind, event in records.items():
        path = Path(event["path"])
        checksum = file_identity(path, directory / "file_identities")
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        identity = saved["identity"]
        if "sha256" in event:
            if checksum != event["sha256"] or digest_json(identity) != event["artifact_identity_sha256"]:
                raise ValueError(f"Artifact changed since the producer recorded it: {kind}")
        elif any(identity[field] != manifest[field] for field in ("case_ids", "config", "assets", "code_sha256")):
            raise ValueError(f"Unsealed artifact does not match its original producer: {kind}")
        artifacts[kind] = {"path": str(path), "sha256": checksum,
                           "artifact_identity_sha256": digest_json(identity),
                           "digest_origin": "post_run_seal"}
        del saved
    write_json(destination, {"run_id": manifest["run_id"], "manifest_sha256": digest_json(manifest),
                             "sealed_utc": datetime.now(timezone.utc).isoformat(), "artifacts": artifacts})
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal-run", type=Path, required=True)
    args = parser.parse_args()
    print(seal_run(args.seal_run))
