import json

import pandas as pd
import pytest

from ollaya_ids.cli import _operating_point
from ollaya_ids.metrics import RuntimeStats
from ollaya_ids.models.tabular import fit_mlp
from ollaya_ids.state import decision_question
from ollaya_ids.telemetry import PackageEnergy, _counter_delta, _weighted_mean


def test_timing_keeps_batch_and_per_observation_latency_distinct():
    assert "latency_p95_ms" not in RuntimeStats(2, 0.05).to_dict()
    timing = RuntimeStats(2, 0.05, (0.01, 0.03)).to_dict()
    assert timing["mode"] == "row"
    assert timing["latency_p50_ms"] == pytest.approx(20)
    assert timing["latency_p95_ms"] == pytest.approx(29)


def test_prompt_ablation_preserves_the_class_order():
    original = decision_question()["attack_type"]
    ablated = decision_question("short", "none")["attack_type"]
    assert tuple(original["criteria"]) == tuple(ablated["criteria"])
    assert all(value == "" for value in ablated["criteria"].values())
    assert original["instructions"] != ablated["instructions"]


def test_mlp_keeps_string_class_names_with_early_stopping():
    labels = ["normal", "grayhole"]
    frame = pd.DataFrame({"count": range(60), "protocol": ["a", "b"] * 30})
    truth = pd.Series(labels * 30)
    model = fit_mlp(frame, truth, labels, {"max_iter": 20}, seed=42)
    predicted, probabilities, runtime = model.predict(frame.head(4), rowwise=True)
    assert set(predicted) <= set(labels)
    assert probabilities.shape == (4, 2)
    assert len(runtime.row_seconds) == 4


def test_device_counters_reject_missing_endpoints_and_resets():
    rows = [
        {"elapsed_s": 0, "energy": 100, "watts": 100},
        {"elapsed_s": 1, "energy": 200, "watts": 100},
        {"elapsed_s": 3, "energy": 600, "watts": 300},
    ]
    assert _counter_delta(rows, "energy") == 500
    assert _weighted_mean(rows, "watts") == pytest.approx(500 / 3)
    rows[1]["energy"] = 50
    assert _counter_delta(rows, "energy") is None
    rows[0]["energy"] = None
    assert _counter_delta(rows, "energy") is None


def test_rapl_wraps_and_counts_only_package_zones(tmp_path):
    for name in ("package-0", "core"):
        zone = tmp_path / name
        zone.mkdir()
        (zone / "name").write_text(name)
        (zone / "energy_uj").write_text("900000")
        (zone / "max_energy_range_uj").write_text("1000000")
    meter = PackageEnergy(tmp_path)
    (tmp_path / "package-0" / "energy_uj").write_text("100000")
    assert meter.read() == pytest.approx(0.2)


def test_operating_point_uses_validation_and_keeps_test_errors(tmp_path):
    val, test = tmp_path / "validation", tmp_path / "test"
    labels = ["normal", "normal", "grayhole", "grayhole"]
    for directory, ids, scores in [
        (val, [1, 2, 3, 4], [0.1, 0.3, 0.2, 0.9]),
        (test, [5, 6, 7, 8], [0.1, 0.8, 0.1, 0.95]),
    ]:
        directory.mkdir()
        (directory / "metrics.json").write_text(json.dumps({"eval_split": directory.name}))
        pd.DataFrame({
            "row_id": ids, "true_label": labels, "probability_normal": [1 - x for x in scores],
        }).to_csv(directory / "predictions.csv", index=False)
    result = _operating_point(val, test, target_fpr=0)
    assert result["attack_threshold"] == pytest.approx(0.9)
    assert result["test_fpr_at_threshold"] == 0
    assert result["test_fnr_at_threshold"] == 0.5
