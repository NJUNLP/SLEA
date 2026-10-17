from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slea.prompts import LANGUAGES
from slea import weighted_value


def test_weighted_targets_use_unrounded_offsets_and_english_hidden_state():
    facts = [{"case_id": 7, "Vw": torch.arange(10).reshape(5, 2).float()}]
    offsets = torch.arange(10).reshape(5, 2).float() + .12345
    weights = [.1, .2, .3, .1, .3]
    saved = {"mode": "qpcomb", "weights": [weights], "records": [{"case_id": 7, "deltas": offsets}]}
    targets = weighted_value.weighted_targets(saved, facts, "cpu")
    expected = facts[0]["Vw"][0] + (torch.tensor(weights).unsqueeze(1) * offsets).sum(0)
    torch.testing.assert_close(targets, expected.unsqueeze(1), atol=0, rtol=0)
    saved = {"mode": "qp_nllkl", "records": [{"case_id": 7, "delta": torch.tensor([.12345, .23456])}]}
    torch.testing.assert_close(weighted_value.weighted_targets(saved, facts, "cpu")[:, 0],
                               facts[0]["Vw"][0] + saved["records"][0]["delta"], atol=0, rtol=0)
    saved["records"][0]["case_id"] = 8
    with pytest.raises(ValueError, match="edited facts"):
        weighted_value.weighted_targets(saved, facts, "cpu")


@pytest.mark.parametrize("mode,count", [("qpcomb", 5), ("qp_nllkl", 1)])
def test_value_modes_retain_full_five_language_requests(monkeypatch, mode, count):
    weights = np.array([.1, .2, .3, .1, .3])
    monkeypatch.setattr(weighted_value, "qp_weights_for_fact", lambda *args: (weights, weights))
    calls = []

    def optimize(model, tok, requests, hp, layer, w):
        assert list(requests) == LANGUAGES
        calls.append(w.clone())
        return torch.zeros(2), torch.tensor([.125, .375])

    monkeypatch.setattr(weighted_value, "compute_z_weighted", optimize)
    data = {lang: {"prompt": "Entity knows", "subject": "Entity", "target_new": "New"} for lang in LANGUAGES}
    entries = [{"case_id": 7, "eval": data}]
    facts = [{"case_id": 7, "Vw": torch.arange(10).reshape(5, 2).float()}]
    saved = weighted_value.fit_weighted_values(None, None, entries, facts, None, None, SimpleNamespace(layers=[7,8,9,10,11]), mode)
    assert len(calls) == count
    if mode == "qpcomb":
        torch.testing.assert_close(torch.stack(calls), torch.eye(5), atol=0, rtol=0)
    assert saved["weights"] == [weights.tolist()]
    assert saved["records"][0]["Vw0"].tolist() == [0., 1.]
