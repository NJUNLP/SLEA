import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from slea import sae_capture
from slea.artifacts import digest_json, sha256_file
from slea.prompts import LANGUAGES


class Encoded(dict):
    def to(self, device):
        return Encoded({key: value.to(device) for key, value in self.items()})


class Tokenizer:
    padding_side = "right"

    def encode(self, text):
        return [ord(char) % 7 + 1 for char in text]

    def __call__(self, texts, padding=True, return_tensors="pt"):
        ids = [self.encode(text) for text in texts]
        width = max(map(len, ids))
        return Encoded(input_ids=torch.tensor([row + [0] * (width - len(row)) for row in ids]),
                       attention_mask=torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in ids]))


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.down_proj = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.mlp.down_proj.weight.copy_(torch.eye(2))

    def forward(self, hidden):
        return (self.mlp.down_proj(hidden) + 2,)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(11)] + [Block()])
        self.config = SimpleNamespace(_attn_implementation="test_double")

    def forward(self, input_ids, attention_mask):
        hidden = torch.stack([input_ids, -input_ids], dim=-1).float()
        return self.model.layers[11](hidden)


@pytest.fixture
def sae(tmp_path):
    generator = torch.Generator().manual_seed(17)
    checkpoint = tmp_path / "sae.pt"
    torch.save({"W_enc": torch.randn(1000, 2, generator=generator),
                "W_dec": torch.randn(2, 1000, generator=generator),
                "b_enc": torch.randn(1000, generator=generator), "b_dec": torch.tensor([100., 100.])}, checkpoint)
    return sae_capture.TopKSAE(checkpoint, "cpu")


def test_sae_topk_preserves_encoder_formula_without_decoder_centering(sae):
    values = torch.tensor([[1., 2.], [-1., 3.]])
    dense, codes = sae.codes(values)
    expected = torch.relu(values @ sae.W_enc.T + sae.b_enc)
    assert torch.equal(dense, expected)
    mask = torch.zeros_like(dense).scatter_(-1, torch.topk(expected, 100, dim=-1).indices, 1.)
    assert torch.equal(codes, expected * mask)
    sae.b_dec.fill_(-100)
    assert torch.equal(sae.codes(values)[1], codes)


@pytest.mark.parametrize("top_k", [None, 1000, 1001])
def test_sae_full_code_returns_separate_clone(sae, top_k):
    sae.top_k = top_k
    dense, code = sae.codes(torch.ones(1, 2))
    assert torch.equal(code, dense) and code.data_ptr() != dense.data_ptr()


def test_sae_checkpoint_rejects_wrong_feature_shape(tmp_path):
    checkpoint = tmp_path / "bad.pt"
    torch.save({"W_enc": torch.zeros(3, 2), "W_dec": torch.zeros(2, 3),
                "b_enc": torch.zeros(3), "b_dec": torch.zeros(2)}, checkpoint)
    with pytest.raises(ValueError, match="65536-feature"):
        sae_capture.load_sae(checkpoint, "cpu")


def test_capture_subject_index_not_last_prompt_token():
    tok, model = Tokenizer(), Model()
    texts, positions = ["abcdef", "xy", "z"], [2, 0, 0]
    residual, keys = sae_capture.capture_resid_and_key(model, tok, texts, positions, "cpu", batch_size=2)
    expected = torch.tensor([[tok.encode(text)[idx], -tok.encode(text)[idx]] for text, idx in zip(texts, positions)]).float()
    assert torch.equal(keys, expected)
    assert torch.equal(residual, expected + 2)
    assert not model.model.layers[11]._forward_hooks
    assert not model.model.layers[11].mlp.down_proj._forward_hooks


def test_residual_primary_is_shared_minus_constructed_cached(sae):
    generator = torch.Generator().manual_seed(43)
    n = 2
    residuals = torch.randn(n * 5, 2, generator=generator)
    bare = torch.randn(n * 5, 2, generator=generator)
    keys = [{11: torch.randn(5, 2, generator=generator)} for _ in range(n)]
    stars = [torch.randn(2, generator=generator) for _ in range(n)]
    weight = torch.randn(2, 2, generator=generator)
    meta = [(fi, li, lang) for fi in range(n) for li, lang in enumerate(LANGUAGES)]
    result, per_fact, diagnostics = sae_capture.residual_differences(residuals, bare, keys, stars, meta, weight, sae, "cpu")
    cached, shared = [], []
    for index, (fi, li, _) in enumerate(meta):
        base = residuals[index] - weight @ bare[index]
        cached.append(base + weight @ keys[fi][11][li])
        shared.append(base + weight @ stars[fi])
    delta = sae.codes(torch.stack(shared))[1] - sae.codes(torch.stack(cached))[1]
    for li, lang in enumerate(LANGUAGES):
        rows = delta[li::5]
        assert torch.equal(result["mean_diff"][lang], rows.mean(0))
        assert torch.equal(result["mean_absdiff"][lang], rows.abs().mean(0))
        expected_freq = (rows.abs() >= torch.topk(rows.abs(), 100).values[:, -1:]).float().mean(0)
        assert torch.equal(result["top100_freq"][lang], expected_freq)
    assert result["n_per_lang"] == dict.fromkeys(LANGUAGES, n)
    assert len(per_fact) == 10 and len(diagnostics) == 6
    assert per_fact[0]["top_diff"] == delta[0][per_fact[0]["top_idx"]].tolist()
    actual_difference = sae.codes(torch.stack(shared))[1] - sae.codes(residuals)[1]
    assert not torch.equal(delta, actual_difference)


def test_zero_difference_retains_top_frequency_ties(sae):
    residuals = torch.ones(5, 2)
    keys = [{11: torch.ones(5, 2)}]
    meta = [(0, li, lang) for li, lang in enumerate(LANGUAGES)]
    result, _, _ = sae_capture.residual_differences(residuals, residuals, keys, [torch.ones(2)], meta, torch.eye(2), sae, "cpu")
    for lang in LANGUAGES:
        assert torch.equal(result["mean_absdiff"][lang], torch.zeros(1000))
        assert torch.equal(result["top100_freq"][lang], torch.ones(1000))


def test_monolingual_is_sentence_weighted_last_unpadded_token(sae):
    model, tok = Model(), Tokenizer()
    texts = ["a", "abcdef", "xy"]
    sentences = dict.fromkeys(LANGUAGES, texts)
    result = sae_capture.capture_monolingual_profiles(model, tok, sae, sentences, "cpu", batch_size=2)
    rows = torch.tensor([[tok.encode(text)[-1] + 2, -tok.encode(text)[-1] + 2] for text in texts]).float()
    code = sae.codes(rows)[1]
    expected = (code[:2].sum(0) + code[2:].sum(0)) / 3
    for lang in LANGUAGES:
        assert torch.equal(result["mean_act"][lang], expected)
        assert torch.equal(result["freq"][lang], (code != 0).float().mean(0))
        assert result["n"][lang] == 3
    assert not model.model.layers[11]._forward_hooks


def test_capture_rejects_left_padding(sae, tmp_path):
    tok = Tokenizer()
    tok.padding_side = "left"
    with pytest.raises(ValueError, match="right padding"):
        sae_capture.capture_monolingual_profiles(Model(), tok, sae, dict.fromkeys(LANGUAGES, ["a"]), "cpu")
    with pytest.raises(ValueError, match="right padding"):
        sae_capture.capture_residual_analysis(Model(), tok, [], [], [], tmp_path / "unused.pt", tmp_path, "cpu")


def write_sentences(directory, rows):
    for lang in LANGUAGES:
        (directory / f"mono_{lang}.jsonl").write_text("".join(json.dumps({"text": text}) + "\n" for text in rows))


def test_sentence_cache_preserves_prefix_without_refiltering(tmp_path):
    write_sentences(tmp_path, [" short ", " short ", "third"])
    sentences, inputs = sae_capture.load_sentences(tmp_path, 2)
    assert sentences == dict.fromkeys(LANGUAGES, [" short ", " short "])
    assert inputs["en"]["selected_sha256"] == digest_json([" short ", " short "])
    assert inputs["en"]["sha256"] == sha256_file(tmp_path / "mono_en.jsonl")
    with pytest.raises(ValueError, match="no network fallback"):
        sae_capture.load_sentences(tmp_path, 4)
    with pytest.raises(ValueError, match="positive"):
        sae_capture.load_sentences(tmp_path, 0)
    (tmp_path / "mono_en.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        sae_capture.load_sentences(tmp_path, 2)


@pytest.mark.parametrize("field,value", [("alpha", 0), ("value_mode", "qp_nllkl"), ("protection_split", "half"),
                                        ("evaluation_neighborhood", "fresh"), ("dataset_format", "bmike15")])
def test_residual_capture_rejects_other_protocols(field, value):
    config = yaml.safe_load((Path(__file__).parents[1] / "configs/qwen3_8b_n50.yaml").read_text())
    sae_capture.validate_residual_profile(config, "slea")
    with pytest.raises(ValueError, match="main-model SLEA"):
        sae_capture.validate_residual_profile({**config, field: value}, "slea")
    with pytest.raises(ValueError, match="main-model SLEA"):
        sae_capture.validate_residual_profile(config, "en_key")


def test_residual_capture_records_case_identity_and_artifact_hashes(tmp_path, monkeypatch, sae):
    monkeypatch.setattr(sae_capture, "load_sae", lambda *args: sae)
    entries = [{"case_id": 97, "eval": {lang: {"prompt": "a {} z", "subject": "b", "target_new": "x"} for lang in LANGUAGES}}]
    keys, stars = [{11: torch.ones(5, 2)}], [{11: torch.ones(2, dtype=torch.float64)}]
    result = sae_capture.capture_residual_analysis(Model(), Tokenizer(), entries, keys, stars, tmp_path / "unused", tmp_path, "cpu")
    assert result["n_facts"] == 1 and result["n_prompts"] == 5
    for artifact in result["artifacts"].values():
        assert sha256_file(tmp_path / artifact["path"]) == artifact["sha256"]
    prompts = json.loads((tmp_path / "sae_prompts.json").read_text())
    assert all(row["case_id"] == 97 and row["subject_token_index"] == 2 for row in prompts)
    assert result["prompt_sha256"] == digest_json(prompts)
    assert {row["case_id"] for row in json.loads((tmp_path / "sae_per_fact.json").read_text())} == {97}
    with pytest.raises(FileExistsError):
        sae_capture.save_aggregate(tmp_path / "sae_residuals.pt", {})


def test_monolingual_cli_manifest_completed_or_failed(tmp_path, monkeypatch, sae):
    sentences = tmp_path / "sentences"
    sentences.mkdir()
    write_sentences(sentences, ["a", "abcdef"])
    checkpoint = tmp_path / "input.pt"
    checkpoint.write_bytes(b"test checkpoint identity")
    output = tmp_path / "outputs"
    output.mkdir()
    monkeypatch.setattr(sae_capture, "load_paths", lambda *args: {"output_root": output, "cache_root": tmp_path / "cache", "model": tmp_path})
    monkeypatch.setattr(sae_capture, "identify_assets", lambda *args: {"model/config.json": "test", "dataset/unused": "not-copied"})
    monkeypatch.setattr(sae_capture, "load_sae", lambda *args: sae)
    monkeypatch.setattr("slea.pipeline.load_model", lambda *args: (Model(), Tokenizer()))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "test_double")
    config = Path(__file__).parents[1] / "configs/qwen3_8b_n50.yaml"
    argv = ["sae_capture", "--config", str(config), "--paths", "unused", "--sae-checkpoint", str(checkpoint),
            "--sentences", str(sentences), "--n-sentences", "2", "--device", "cpu", "--run-id", "profiles"]
    monkeypatch.setattr(sys, "argv", argv)
    sae_capture.main()
    manifest = json.loads((output / "profiles/manifest.json").read_text())
    assert manifest["status"] == "completed" and manifest["weights_modified"] is False
    assert manifest["assets"] == {"model/config.json": "test"}
    assert manifest["sae_checkpoint"]["sha256"] == sha256_file(checkpoint)
    assert manifest["aggregate"]["sha256"] == sha256_file(output / "profiles/sae_profiles.pt")
    assert manifest["sentence_inputs"]["en"]["selected_count"] == 2
    with pytest.raises(FileExistsError):
        sae_capture.main()
    monkeypatch.setattr(sys, "argv", [*argv[:-1], "failed"])
    def fail(*args):
        raise RuntimeError("capture failure")
    monkeypatch.setattr(sae_capture, "capture_monolingual_profiles", fail)
    with pytest.raises(RuntimeError, match="capture failure"):
        sae_capture.main()
    assert json.loads((output / "failed/manifest.json").read_text())["status"] == "failed"
    assert not (output / "failed/sae_profiles.pt").exists()


def test_edit_runner_restores_weights_after_sae_capture_failure(tmp_path, monkeypatch):
    from slea import pipeline, run
    model, tok = Model(), Tokenizer()
    weight = model.model.layers[11].mlp.down_proj.weight
    original = weight.detach().clone()
    layers = [7, 8, 9, 10, 11]
    entries = [{"case_id": 97, "edit": {"prompt": "a {} z", "subject": "b", "target_new": "x"},
                "eval": {lang: {} for lang in LANGUAGES}}]
    prepared = {"contexts": {lang: [["{}"]] for lang in LANGUAGES},
                "phase_a": [{"case_id": 97, "Vw": torch.ones(5, 2), "target_align": torch.ones(2)}],
                "keys": [{layer: torch.ones(5, 2) for layer in layers}],
                "neighbors": [{"keys": {layer: torch.ones(1, 1, 2) for layer in layers}, "lens": torch.tensor([1])}],
                "pre_predictions": {"97": {}}, "inverse_metrics": {layer: torch.eye(2).double() for layer in layers}}
    class Cache:
        def __init__(self, *args):
            self.events = []

        def get(self, name, builder):
            return prepared[name]
    monkeypatch.setattr(run, "Cache", Cache)
    monkeypatch.setattr(run, "load_paths", lambda *args: {"output_root": tmp_path / "out", "cache_root": tmp_path / "cache",
                                                        "model": tmp_path, "dataset": tmp_path, "covariance_dir": tmp_path})
    monkeypatch.setattr(run, "load_entries", lambda *args: entries)
    monkeypatch.setattr(run, "neighborhood_audit", lambda *args: {})
    monkeypatch.setattr(run, "identify_assets", lambda *args: {})
    monkeypatch.setattr(pipeline, "load_model", lambda *args: (model, tok))
    monkeypatch.setattr(pipeline, "load_covariances", lambda *args: {})
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "test_double")
    monkeypatch.setattr(run.memit_write, "snapshot_weights", lambda *args: {"model.layers.11.mlp.down_proj.weight": original})
    monkeypatch.setattr(run.memit_write, "make_cur_zs_fn", lambda *args: None)
    monkeypatch.setattr(run.memit_write, "execute_pairs_solve", lambda *args: {})
    monkeypatch.setattr(run, "opt_key_of", lambda *args: torch.ones(2).double())
    monkeypatch.setattr(run, "select_fire_positions", lambda *args, **kwargs: [(0, 0)])
    def apply(*args):
        with torch.no_grad():
            weight.add_(1)
    monkeypatch.setattr(pipeline, "apply_deltas", apply)
    monkeypatch.setattr(pipeline, "evaluate", lambda *args: {})
    def fail(*args):
        assert not torch.equal(weight, original)
        raise RuntimeError("residual capture failure")
    monkeypatch.setattr(sae_capture, "capture_residual_analysis", fail)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"test identity")
    config = Path(__file__).parents[1] / "configs/qwen3_8b_n50.yaml"
    monkeypatch.setattr(sys, "argv", ["run", "--config", str(config), "--paths", "unused", "--n", "1",
                                      "--device", "cpu", "--run-id", "failure", "--sae-residual-checkpoint", str(checkpoint)])
    run.main.__globals__["contexts"].CONTEXT_TEMPLATES_CACHE.clear()
    with pytest.raises(RuntimeError, match="residual capture failure"):
        run.main()
    manifest = json.loads((tmp_path / "out/failure/manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["weights_restored"] is True
    assert torch.equal(weight, original)
    assert not (tmp_path / "out/failure/result.json").exists()


def test_prepare_only_rejects_sae_capture_before_loading_model(monkeypatch):
    from slea.run import main
    config = Path(__file__).parents[1] / "configs/qwen3_8b_n50.yaml"
    monkeypatch.setattr(sys, "argv", ["run", "--config", str(config), "--paths", "unused", "--prepare-only",
                                      "--sae-residual-checkpoint", "unused.pt"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
