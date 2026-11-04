"""Spec 21.18 (experiment comparison) and 21.19 (statistical analysis)."""
import numpy as np
import pytest
from scipy import stats as sps

from dq4ml.errors import DQError
from dq4ml.stats import holm, mcnemar, paired_t, wilcoxon_paired

from .conftest import base_cfg


def test_compare_same_seeds_gives_paired_tests(service, cls_dataset):
    a = service.run("ws", base_cfg(cls_dataset["id"], repeats=6, remediation={"method": "median"}))
    b = service.run("ws", base_cfg(cls_dataset["id"], repeats=6, remediation={"method": "knn"}))
    out = service.compare("ws", [a["id"], b["id"]])
    g = out["groups"][0]
    assert g["varying_factors"] == ["remediation"]
    assert len(g["pairwise"]["wilcoxon_across_runs"]) == 1
    assert len(g["pairwise"]["mcnemar_run1"]) == 1
    assert set(g["rankings"]["f1"]["by_remediated_score"]) == {a["id"], b["id"]}


def test_compare_mixed_tasks_warns(service, cls_dataset, reg_dataset):
    a = service.run("ws", base_cfg(cls_dataset["id"]))
    b = service.run("ws", base_cfg(cls_dataset["id"], split={"test_size": 0.3, "seed": 1}))
    c = service.run("ws", {"dataset_id": reg_dataset["id"], "target": "y", "issue": "missing", "remediation": {"method": "mean"},
                           "model": {"name": "linear_regression"}, "explain": {"enabled": False}})
    out = service.compare("ws", [a["id"], b["id"], c["id"]])
    assert len(out["groups"]) == 2 and out["warnings"]
    cls_group = [g for g in out["groups"] if g["task_type"] == "classification"][0]
    assert "note" in cls_group["pairwise"]           # different test splits -> no paired test


def test_compare_needs_two(service, cls_dataset):
    a = service.run("ws", base_cfg(cls_dataset["id"]))
    with pytest.raises(DQError):
        service.compare("ws", [a["id"]])


def test_mcnemar_exact_and_chi2():
    y = np.array(["a"] * 100)
    pa = np.array(["a"] * 90 + ["b"] * 10)
    pb = np.array(["a"] * 95 + ["b"] * 5)
    r = mcnemar(y, pa, pb, "A", "B")
    # A wrong on 90..99, B wrong on 95..99 -> only B correct on 90..94 (5 pairs)
    assert r["discordant_pairs"] == 5 and "exact" in r["variant"]
    assert r["p_value"] == pytest.approx(2 * sps.binom.cdf(0, 5, 0.5))
    rng = np.random.default_rng(0)
    y = rng.choice(["a", "b"], 400)
    pa = np.where(rng.uniform(size=400) < 0.7, y, "a")
    pb = np.where(rng.uniform(size=400) < 0.9, y, "a")
    r = mcnemar(y, pa, pb, "A", "B")
    n01, n10 = r["only_a_correct"], r["only_b_correct"]
    assert r["discordant_pairs"] >= 25
    assert r["statistic"] == pytest.approx((abs(n01 - n10) - 1) ** 2 / (n01 + n10))


def test_mcnemar_identical_models():
    y = np.array(["a", "b"] * 10)
    r = mcnemar(y, y, y, "A", "B")
    assert r["applicable"] is False and r["p_value"] is None


def test_wilcoxon_refuses_too_few_runs():
    r = wilcoxon_paired([0.8, 0.82, 0.81], [0.7, 0.71, 0.73], "A", "B", "f1 per run")
    assert r["applicable"] is False and r["p_value"] is None
    assert r["minimum_possible_p"] == pytest.approx(0.25)
    x = [0.81, 0.83, 0.80, 0.84, 0.82, 0.85, 0.79]
    y = [0.71, 0.74, 0.70, 0.76, 0.72, 0.73, 0.70]
    r = wilcoxon_paired(x, y, "A", "B", "f1")
    assert r["applicable"] and r["p_value"] == pytest.approx(sps.wilcoxon(x, y).pvalue)


def test_paired_t_and_holm():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.5])
    y = np.array([1.1, 2.3, 2.9, 4.6, 5.9])
    r = paired_t(x, y, "A", "B")
    assert r["p_value"] == pytest.approx(sps.ttest_rel(x, y).pvalue)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([None, 0.02]) == [None, 0.02]


def test_single_run_has_no_across_run_claim(service, cls_dataset):
    r = service.run("ws", base_cfg(cls_dataset["id"]))["result"]
    ar = r["statistics"]["across_runs"]
    assert ar["n_runs"] == 1 and ar["tests"] == [] and "single run" in ar["note"].lower()
