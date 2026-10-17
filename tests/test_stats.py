import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy import stats as sstats

from slea.stats import SEED, mcnemar_eff, paired_statistics, wilcoxon_loc


def test_bootstrap_matches_sequential_legacy_draw_order():
    first = {"2": .8, "10": .4, "7": .9, "1": .1}
    second = {"2": .2, "10": .5, "7": .7, "1": .2}
    result = wilcoxon_loc(first, second)
    diff = np.array([first[key] - second[key] for key in sorted(first)])
    rng = np.random.default_rng(SEED)
    expected = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10000)])
    bounds = np.percentile(expected, [2.5, 97.5])
    assert [result["ci_lo"], result["ci_hi"]] == list(bounds)
    assert result["wilcoxon_p"] == sstats.wilcoxon(diff, alternative="two-sided").pvalue
    assert result == wilcoxon_loc(first, second)


def test_zero_differences_preserve_no_wilcoxon_convention():
    result = wilcoxon_loc({"1": .3, "2": .5}, {"1": .3, "2": .5})
    assert result["wilcoxon_p"] is None
    assert result["ci_lo"] == result["ci_hi"] == result["mean_diff"] == 0
    assert result["ties"] == 2


def test_mcnemar_aligns_case_language_not_row_order():
    def data(values):
        return {"per_entry": [{"case_id": index, "lang_results": {"en": {"efficacy": value}}}
                              for index, value in values]}
    first = data([(2, 1), (3, 1), (4, 1), (5, 0), (6, 1)])
    second = data([(6, 1), (5, 1), (4, 0), (3, 0), (2, 0)])
    result = mcnemar_eff(first, second)
    assert (result["b"], result["c"], result["discordant"]) == (3, 1, 4)
    assert result["exact_p"] == sstats.binomtest(1, 4, .5, alternative="two-sided").pvalue
    assert mcnemar_eff(first, first)["exact_p"] == 1.


def test_statistics_reject_different_edited_sets(tmp_path, monkeypatch):
    result = {"per_entry": [{"lang_results": {"en": {"locality": 1., "efficacy": 1.}}}]}
    manifests = [{"case_ids": [1]}, {"case_ids": [2]}]
    monkeypatch.setattr("slea.stats.load_run", lambda path: (result, manifests[int(path)]))
    with pytest.raises(ValueError, match="identical ordered edit sets"):
        paired_statistics("0", "1")


@pytest.mark.parametrize("same_protocol", [False, True])
def test_statistics_reject_different_evaluation_neighborhoods(monkeypatch, same_protocol):
    first = {"evaluation_neighborhood": "fresh", "fresh_neighborhoods": {"selected_prompt_sha256": "first"},
             "per_entry": [{"lang_results": {"en": {"locality": 1., "efficacy": 1.}}}]}
    second = {**first, "evaluation_neighborhood": "fresh" if same_protocol else "original",
              "fresh_neighborhoods": {"selected_prompt_sha256": "second"}}
    manifest = {"case_ids": [1], "assets": {"model": "hash"}}
    monkeypatch.setattr("slea.stats.load_run", lambda path: ([first, second][int(path)], manifest))
    with pytest.raises(ValueError, match="fresh evaluation prompts" if same_protocol else "neighborhood protocol"):
        paired_statistics("0", "1")


def routing_example():
    def data(order, values):
        return {'per_entry': [{'case_id': cid, 'lang_results': {lang: {'efficacy': float(cid % 2), 'generality': .5,
                                                                 'locality': values[cid] + offset}
                              for lang, offset in [('en', 0), ('zh', .1)]}} for cid in order]}
    first = data([1, 2, 3, 4], {1: .1, 2: .2, 3: .3, 4: .5})
    second = data([4, 3, 2, 1], {1: .2, 2: .4, 3: .3, 4: .4})
    diagnostic = {'case_ids': [3, 1, 4, 2], 'a_min': [.5, .4, .7, .8], 'weak_facts': [1, 3], 'weak_threshold': .62, 'edit_pairs': 6}
    return first, second, diagnostic


def test_routing_groups_join_diagnostic_ids_and_correlate_weak_subset():
    from slea.stats import routing_groups
    first, second, diagnostic = routing_example()
    result = routing_groups(first, second, diagnostic, .62)
    weak, strong = result['groups']['weak'], result['groups']['strong']
    assert weak['case_ids'] == ['1', '3'] and strong['case_ids'] == ['2', '4']
    assert weak['first']['locality'] == pytest.approx(.25)
    assert weak['second']['locality'] == pytest.approx(.3)
    assert weak['locality']['mean_diff'] == pytest.approx(-.05)
    assert weak['locality_pearson'] == pytest.approx(np.corrcoef([.15, .35], [.25, .35])[0, 1])
    assert strong['locality_pearson'] is None
    assert result['amin_by_case'] == {'3': .5, '1': .4, '4': .7, '2': .8}


@pytest.mark.parametrize('invalid', ['duplicate', 'missing', 'membership', 'threshold', 'length', 'pairs'])
def test_routing_rejects_misaligned_inputs(invalid):
    from slea.stats import routing_groups
    first, second, diagnostic = routing_example()
    if invalid == 'duplicate':
        diagnostic['case_ids'][0] = 1
    elif invalid == 'missing':
        second['per_entry'].pop()
    elif invalid == 'membership':
        diagnostic['weak_facts'] = [1, 2]
    elif invalid == 'threshold':
        diagnostic['weak_threshold'] = .7
    elif invalid == 'length':
        diagnostic['a_min'].pop()
    else:
        diagnostic['edit_pairs'] = 4
    with pytest.raises(ValueError):
        routing_groups(first, second, diagnostic, .62)


def test_routing_empty_group_is_explicit():
    from slea.stats import routing_groups
    first, second, diagnostic = routing_example()
    diagnostic.update(a_min=[.8] * 4, weak_facts=[], edit_pairs=4)
    result = routing_groups(first, second, diagnostic, .62)
    assert result['groups']['weak']['n'] == 0 and result['groups']['weak']['first'] is None
