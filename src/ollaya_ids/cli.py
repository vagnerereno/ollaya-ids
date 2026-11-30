from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import pandas as pd
import yaml
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from .artifacts import environment_info, write_json, write_metric_tables, write_prediction_table
from .config import load_config, with_overrides
from .constants import CLASS_DESCRIPTIONS
from .data import load_ereno, select_features
from .metrics import evaluate_predictions
from .models.decision_api import DecisionApiClassifier, DecisionApiConfig
from .models.tabular import fit_mlp, fit_random_forest, fit_xgboost
from .splits import apply_manifest, load_manifest, make_splits, save_manifest
from .state import decision_question, labeled_request, row_to_state
from .telemetry import ResourceMonitor


def _load_dataset(config: dict[str, Any]) -> tuple[pd.DataFrame, Any, list[str]]:
    dataset = config["dataset"]
    frame, profile = load_ereno(
        dataset["path"],
        section=dataset.get("section", "csv"),
        label_column=dataset.get("label_column", "class"),
        drop_conflicting=bool(dataset.get("drop_conflicting", True)),
        drop_duplicates=bool(dataset.get("drop_duplicates", True)),
    )
    features = select_features(
        frame,
        dataset.get("feature_profile", "decision"),
        dataset.get("label_column", "class"),
    )
    return frame, profile, features


def _paths(config: dict[str, Any]) -> tuple[Path, Path]:
    root = Path(config.get("output_dir", "artifacts"))
    return root, root / "splits.csv"


def _split_signature(config: dict[str, Any], fingerprint: str) -> dict[str, Any]:
    split = config["split"]
    dataset = config["dataset"]
    return {
        "dataset_fingerprint": fingerprint,
        "section": dataset.get("section", "csv"),
        "drop_conflicting": bool(dataset.get("drop_conflicting", True)),
        "drop_duplicates": bool(dataset.get("drop_duplicates", True)),
        "seed": int(config.get("seed", 42)),
        "strategy": split.get("strategy", "stratified"),
        "train_size": float(split.get("train_size", 0.7)),
        "validation_size": float(split.get("validation_size", 0.15)),
    }


def _prepare(config: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    frame, profile, features = _load_dataset(config)
    root, manifest_path = _paths(config)
    split = config["split"]
    label_column = config["dataset"].get("label_column", "class")
    manifest = make_splits(
        frame,
        label_column=label_column,
        strategy=split.get("strategy", "stratified"),
        train_size=float(split.get("train_size", 0.7)),
        validation_size=float(split.get("validation_size", 0.15)),
        seed=int(config.get("seed", 42)),
    )
    save_manifest(manifest, manifest_path)
    write_json(root / "dataset_profile.json", profile.to_dict())
    write_json(root / "split_config.json", _split_signature(config, profile.fingerprint))
    summary = (
        manifest.groupby(["split", label_column], observed=True)
        .size()
        .rename("samples")
        .reset_index()
    )
    summary.to_csv(root / "split_summary.csv", index=False)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return apply_manifest(frame, manifest), features


def _prepared_dataset(config: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    root, manifest_path = _paths(config)
    if not manifest_path.exists():
        return _prepare(config)
    frame, profile, features = _load_dataset(config)
    split_config_path = root / "split_config.json"
    if not split_config_path.exists():
        return _prepare(config)
    stored = json.loads(split_config_path.read_text(encoding="utf-8"))
    if stored != _split_signature(config, profile.fingerprint):
        return _prepare(config)
    return apply_manifest(frame, load_manifest(manifest_path)), features


def command_inspect(args: argparse.Namespace) -> None:
    config = with_overrides(
        load_config(args.config),
        {"dataset.section": args.section, "dataset.feature_profile": args.feature_profile},
    )
    frame, profile, features = _load_dataset(config)
    print(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))
    print(f"features ({len(features)}): {', '.join(features)}")
    print(frame[config["dataset"].get("label_column", "class")].value_counts().to_string())


def command_prepare(args: argparse.Namespace) -> None:
    config = with_overrides(
        load_config(args.config),
        {
            "dataset.section": args.section,
            "dataset.feature_profile": args.feature_profile,
            "split.strategy": args.strategy,
        },
    )
    joined, features = _prepare(config)
    print(f"Prepared {len(joined):,} rows with {len(features)} features")
    print(joined.groupby("split").size().to_string())


def command_baseline(args: argparse.Namespace) -> None:
    config = with_overrides(
        load_config(args.config),
        {
            "baseline.xgboost.device": args.device,
            "baseline.random_forest.jobs": args.jobs,
            "baseline.xgboost.jobs": args.jobs,
            "dataset.section": args.section,
            "dataset.feature_profile": args.feature_profile,
        },
    )
    frame, features = _prepared_dataset(config)
    label_column = config["dataset"].get("label_column", "class")
    labels = list(CLASS_DESCRIPTIONS)
    train = _train_subset(frame, label_column, args.train_fraction, config)
    test = _evaluation_subset(frame, label_column, args.eval_split, args.max_samples, config)
    device = (
        config["baseline"]["xgboost"].get("device", "cuda") if args.model == "xgboost" else "cpu"
    )
    feature_profile = config["dataset"].get("feature_profile", "decision")
    run_name = args.run_name or (
        args.model if feature_profile == "decision" else f"{args.model}-{feature_profile}"
    )
    output_dir = _result_dir(config, run_name, args.profile)
    trainer = {"random-forest": fit_random_forest, "xgboost": fit_xgboost, "mlp": fit_mlp}[args.model]
    options = config["baseline"].get(args.model.replace("-", "_"), {})
    gpu = (args.gpu_uuid or "auto") if device == "cuda" else None
    model_load_seconds = None
    if args.load_model:
        source = Path(args.load_model)
        previous = json.loads((source.parent / "metrics.json").read_text(encoding="utf-8"))
        expected = {
            "model": args.model, "device": device, "features": features,
            "train_fraction": args.train_fraction, "training_options": options,
            "dataset_split": _dataset_split(config),
        }
        if any(previous.get(key) != value for key, value in expected.items()):
            raise ValueError("Saved model settings differ from this evaluation.")
        started = perf_counter()
        fitted = joblib.load(source)
        model_load_seconds = perf_counter() - started
        if (source.parent / "train" / "resources.json").is_file():
            (output_dir / "train").mkdir()
            shutil.copyfile(
                source.parent / "train" / "resources.json", output_dir / "train" / "resources.json"
            )
    else:
        with _monitor(args, output_dir, "train", gpu=gpu):
            fitted = trainer(
                train[features], train[label_column], labels, options, int(config.get("seed", 42))
            )
        source = output_dir / "model.joblib"
        joblib.dump(fitted, source)
    if args.warmup:
        fitted.predict(train[features].head(args.warmup), rowwise=args.rowwise)
    with _monitor(args, output_dir, "infer", gpu=gpu):
        predictions, probabilities, runtime = fitted.predict(test[features], rowwise=args.rowwise)
    metrics = evaluate_predictions(test[label_column], predictions, probabilities, labels, runtime)
    metrics["model"] = args.model
    metrics["training_seconds"] = fitted.training_seconds
    metrics["model_load_seconds"] = model_load_seconds
    metrics["train_samples"] = len(train)
    metrics["train_fraction"] = args.train_fraction
    metrics["training_options"] = options
    metrics["device"] = device
    metrics["environment"] = environment_info(
        ["numpy", "pandas", "scikit-learn", "xgboost", "ollaya-ids"]
    )

    metrics["model_artifact"] = str(source.resolve())
    metrics["saved_model_bytes"] = source.stat().st_size
    write_prediction_table(
        output_dir / "predictions.csv",
        test,
        predictions,
        probabilities,
        labels,
        label_column,
    )
    _write_evaluation(output_dir, metrics, config, test, label_column, features, args, runtime)
    print(f"{args.model}: macro-F1={metrics['macro_f1']:.4f}")


def _stratified_sample(
    frame: pd.DataFrame, label_column: str, size: int, seed: int
) -> pd.DataFrame:
    if size <= 0 or size >= len(frame):
        return frame.copy()
    sampled, _ = train_test_split(
        frame,
        train_size=size,
        random_state=seed,
        stratify=frame[label_column],
    )
    return sampled.sort_values("row_id").reset_index(drop=True)


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", value).strip("-").lower()


def _train_subset(frame, label_column, fraction, config):
    if not 0 < fraction <= 1:
        raise ValueError("Train fraction must be in (0, 1].")
    train = frame.loc[frame["split"] == "train"]
    size = round(len(train) * fraction)
    if size < train[label_column].nunique():
        raise ValueError("Train subset is too small to represent all classes.")
    return _stratified_sample(train, label_column, size, int(config.get("seed", 42)))


def _evaluation_subset(frame, label_column, split, size, config):
    return _stratified_sample(
        frame.loc[frame["split"] == split], label_column, size, int(config.get("seed", 42))
    )


def _result_dir(config, name, profile):
    if not name or name in {".", ".."} or _safe_name(name) != name:
        raise ValueError("Invalid result directory name.")
    output = _paths(config)[0] / "results" / name
    output.mkdir(parents=True, exist_ok=not profile)
    return output


def _monitor(args, output, phase, *, gpu=None, server_pid=None):
    if not args.profile:
        return nullcontext()
    pids = [os.getpid()] + ([server_pid] if server_pid is not None else [])
    return ResourceMonitor(output / phase, interval=args.sample_interval, gpu=gpu, pids=pids)


def _dataset_split(config):
    profile_path = _paths(config)[0] / "split_config.json"
    return json.loads(profile_path.read_text(encoding="utf-8"))


def _write_evaluation(output, metrics, config, frame, label_column, features, args, runtime):
    pairs = frame[["row_id", label_column]].sort_values("row_id").values.tolist()
    profile = _dataset_split(config)
    signature = {"rows": pairs, "features": features, "dataset": profile}
    metrics["dataset_split"] = profile
    metrics["sample_sha256"] = hashlib.sha256(
        json.dumps(signature, sort_keys=True).encode("utf-8")
    ).hexdigest()
    metrics["eval_split"] = args.eval_split
    metrics["feature_profile"] = config["dataset"].get("feature_profile", "decision")
    metrics["features"] = features
    metrics["warmup_records"] = args.warmup
    if args.profile and runtime.row_seconds:
        pd.DataFrame({
            "row_id": frame["row_id"].to_numpy(),
            "latency_ms": [seconds * 1000 for seconds in runtime.row_seconds],
        }).to_csv(output / "latency.csv", index=False)
    write_metric_tables(output, metrics)


def command_evaluate_api(args: argparse.Namespace) -> None:
    config = with_overrides(
        load_config(args.config),
        {
            "decision_model.base_url": args.base_url,
            "decision_model.endpoint": args.endpoint,
            "decision_model.model": args.model,
            "decision_model.max_test_samples": args.max_samples,
            "dataset.section": args.section,
            "dataset.feature_profile": args.feature_profile,
        },
    )
    frame, features = _prepared_dataset(config)
    label_column = config["dataset"].get("label_column", "class")
    decision = config["decision_model"]
    test = _evaluation_subset(
        frame, label_column, args.eval_split, int(decision.get("max_test_samples", 2000)), config
    )
    labels = list(CLASS_DESCRIPTIONS)
    classifier = DecisionApiClassifier(
        DecisionApiConfig(
            base_url=decision["base_url"],
            endpoint=decision.get("endpoint", "/v1/systemone"),
            api_key=decision.get("api_key", ""),
            model=decision["model"],
            timeout_seconds=float(decision.get("timeout_seconds", 60)),
            state_precision=int(decision.get("state_precision", 6)),
        ),
        features,
        labels,
        instruction=args.instruction,
        descriptions=args.descriptions,
    )
    run_name = args.run_name or _safe_name(decision["model"])
    output_dir = _result_dir(config, run_name, args.profile)
    first_warmup_latency_ms = None
    if args.warmup:
        _, _, warmup, _ = classifier.predict(
            frame.loc[frame["split"] == "train"].head(args.warmup)
        )
        first_warmup_latency_ms = warmup.row_seconds[0] * 1000
    with _monitor(args, output_dir, "infer", gpu=args.gpu_uuid, server_pid=args.server_pid):
        predictions, probabilities, runtime, responses = classifier.predict(test)
    metrics = evaluate_predictions(test[label_column], predictions, probabilities, labels, runtime)
    metrics["model"] = decision["model"]
    metrics["checkpoint"] = args.checkpoint
    metrics["first_warmup_latency_ms"] = first_warmup_latency_ms
    metrics["server_startup_seconds"] = args.server_startup_seconds
    if args.checkpoint and Path(args.checkpoint).is_dir():
        metrics["saved_model_bytes"] = sum(
            artifact.stat().st_size
            for artifact in Path(args.checkpoint).rglob("*")
            if artifact.is_file()
        )
    metrics["inference_device"] = args.inference_device
    metrics["instruction"] = args.instruction
    metrics["descriptions"] = args.descriptions
    metrics["question"] = classifier.question
    metrics["state_truncation_reported"] = sum(
        bool(body.get("state_truncated") or body.get("truncated")
             or (body.get("usage") or {}).get("truncated")
             or (body.get("usage") or {}).get("state_tokens_dropped"))
        for body in responses
    )
    metrics["endpoint"] = f"{decision['base_url']}{decision.get('endpoint', '/v1/systemone')}"
    metrics["feature_profile"] = config["dataset"].get("feature_profile", "decision")
    metrics["environment"] = environment_info(
        ["numpy", "pandas", "scikit-learn", "requests", "ollaya-ids"]
    )

    write_prediction_table(
        output_dir / "predictions.csv",
        test,
        predictions,
        probabilities,
        labels,
        label_column,
    )
    _write_evaluation(output_dir, metrics, config, test, label_column, features, args, runtime)
    print(f"{decision['model']}: macro-F1={metrics['macro_f1']:.4f}")


def command_export_kev(args: argparse.Namespace) -> None:
    config = with_overrides(
        load_config(args.config),
        {
            "dataset.section": args.section,
            "dataset.feature_profile": args.feature_profile,
        },
    )
    frame, features = _prepared_dataset(config)
    label_column = config["dataset"].get("label_column", "class")
    precision = int(config["decision_model"].get("state_precision", 6))
    output_dir = Path(config.get("output_dir", "artifacts")) / "kev"
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "validation", "test"):
        subset = frame.loc[frame["split"] == split]
        if split == "train":
            subset = _train_subset(frame, label_column, args.train_fraction, config)
        destination = output_dir / f"{split}.jsonl"
        with destination.open("w", encoding="utf-8") as handle:
            for _, row in subset.iterrows():
                record = labeled_request(row, features, label_column, precision)
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
        print(f"{split}: {len(subset):,} records -> {destination}")


def command_export_laya(args: argparse.Namespace) -> None:
    config = with_overrides(load_config(args.config), {
        "dataset.section": args.section, "dataset.feature_profile": args.feature_profile,
    })
    frame, features = _prepared_dataset(config)
    label = config["dataset"].get("label_column", "class")
    train = _train_subset(frame, label, args.train_fraction, config)
    precision = int(config["decision_model"].get("state_precision", 6))
    output = _paths(config)[0] / "laya" / "train.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for _, row in train.iterrows():
            record = {
                "state": row_to_state(row, features, precision),
                "questions": decision_question(),
                "expected": {"attack_type": str(row[label])},
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"train: {len(train):,} records -> {output}")


def command_compare(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    results_dir = Path(config.get("output_dir", "artifacts")) / "results"
    rows = []
    for metrics_path in sorted(results_dir.glob("*/metrics.json")):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        resources = {}
        for phase in ("train", "infer"):
            path = metrics_path.parent / phase / "resources.json"
            if path.is_file():
                resources[phase] = json.loads(path.read_text(encoding="utf-8"))
        operating_point = {}
        if args.target_fpr is not None:
            validation = Path(args.validation_results) / metrics_path.parent.name
            operating_point = _operating_point(validation, metrics_path.parent, args.target_fpr)
        rows.append(
            {
                "run": metrics_path.parent.name,
                "model": metrics.get("model"),
                "checkpoint": metrics.get("checkpoint"),
                "samples": metrics.get("samples"),
                "sample_sha256": metrics.get("sample_sha256"),
                "accuracy": metrics.get("accuracy"),
                "balanced_accuracy": metrics.get("balanced_accuracy"),
                "macro_f1": metrics.get("macro_f1"),
                "macro_recall": metrics.get("macro_recall"),
                "weighted_f1": metrics.get("weighted_f1"),
                "brier_multiclass": metrics.get("brier_multiclass"),
                "expected_calibration_error": metrics.get("expected_calibration_error"),
                "intrusion_f1": metrics.get("binary_intrusion", {}).get("f1"),
                "false_positive_rate": metrics.get("binary_intrusion", {}).get(
                    "false_positive_rate"
                ),
                "false_negative_rate": metrics.get("binary_intrusion", {}).get(
                    "false_negative_rate"
                ),
                "latency_ms": metrics.get("runtime", {}).get("latency_ms_per_sample"),
                "latency_p50_ms": metrics.get("runtime", {}).get("latency_p50_ms"),
                "latency_p95_ms": metrics.get("runtime", {}).get("latency_p95_ms"),
                "latency_p99_ms": metrics.get("runtime", {}).get("latency_p99_ms"),
                "inference_mode": metrics.get("runtime", {}).get("mode"),
                "throughput": metrics.get("runtime", {}).get("throughput_samples_per_second"),
                "saved_model_bytes": metrics.get("saved_model_bytes"),
                "model_load_seconds": metrics.get("model_load_seconds"),
                "server_startup_seconds": metrics.get("server_startup_seconds"),
                "first_warmup_latency_ms": metrics.get("first_warmup_latency_ms"),
                **operating_point,
                **{
                    f"{phase}_{key}": resources.get(phase, {}).get(key)
                    for phase in ("train", "infer")
                    for key in (
                        "wall_seconds", "cpu_seconds", "cpu_cores_mean", "rss_peak_sampled_bytes",
                        "gpu_utilization_mean_pct", "gpu_vram_peak_sampled_bytes",
                        "gpu_energy_j", "cpu_package_energy_j",
                    )
                },
            }
        )
    if not rows:
        raise SystemExit(f"No metrics found under {results_dir}")
    signatures = {row["sample_sha256"] for row in rows}
    if args.matched and (None in signatures or len(signatures) != 1):
        raise SystemExit("Matched comparison needs the same dataset, features and evaluated IDs.")
    comparison = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    comparison.to_csv(results_dir / "comparison.csv", index=False)
    print(comparison.to_string(index=False))


def _operating_point(validation_dir, test_dir, target_fpr):
    if not 0 <= target_fpr < 1:
        raise ValueError("Target FPR must be in [0, 1).")
    validation_meta = json.loads((validation_dir / "metrics.json").read_text(encoding="utf-8"))
    test_meta = json.loads((test_dir / "metrics.json").read_text(encoding="utf-8"))
    if validation_meta.get("eval_split") != "validation" or test_meta.get("eval_split") != "test":
        raise ValueError("Choose the operating threshold on validation and report it on test.")
    for key in (
        "model", "checkpoint", "model_artifact", "dataset_split", "features", "instruction",
        "descriptions",
    ):
        if validation_meta.get(key) != test_meta.get(key):
            raise ValueError(f"Validation and test configurations disagree on {key}.")
    validation = pd.read_csv(validation_dir / "predictions.csv")
    test = pd.read_csv(test_dir / "predictions.csv")
    if set(validation["row_id"]) & set(test["row_id"]):
        raise ValueError("Validation and test share row IDs.")
    val_attack = validation["true_label"].ne("normal")
    actual_attack = test["true_label"].ne("normal")
    if val_attack.nunique() != 2 or actual_attack.nunique() != 2:
        raise ValueError("Both partitions need normal and attack cases.")
    fpr, _, thresholds = roc_curve(val_attack, 1 - validation["probability_normal"],
                                   drop_intermediate=False)
    index = (fpr <= target_fpr).nonzero()[0][-1]
    predicted_attack = (1 - test["probability_normal"]).ge(thresholds[index])
    return {
        "attack_threshold": thresholds[index],
        "validation_fpr_target": target_fpr,
        "validation_fpr_at_threshold": fpr[index],
        "test_fpr_at_threshold": predicted_attack[~actual_attack].mean(),
        "test_fnr_at_threshold": (~predicted_attack[actual_attack]).mean(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ollaya-ids")
    parser.add_argument("--config", default="configs/experiment.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def dataset_options(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--section", choices=["csv", "arff", "all"])
        subparser.add_argument("--feature-profile", choices=["decision", "all"])

    def evaluation_options(subparser):
        subparser.add_argument("--eval-split", choices=["validation", "test"], default="test")
        subparser.add_argument("--run-name")
        subparser.add_argument("--warmup", type=int, default=0)
        subparser.add_argument("--profile", action="store_true")
        subparser.add_argument("--sample-interval", type=float, default=1.0)
        subparser.add_argument("--gpu-uuid", help="Explicit NVIDIA device UUID or auto.")

    inspect_parser = subparsers.add_parser("inspect")
    dataset_options(inspect_parser)
    inspect_parser.set_defaults(function=command_inspect)

    prepare_parser = subparsers.add_parser("prepare")
    dataset_options(prepare_parser)
    prepare_parser.add_argument("--strategy", choices=["stratified", "temporal"])
    prepare_parser.set_defaults(function=command_prepare)

    baseline_parser = subparsers.add_parser("baseline")
    dataset_options(baseline_parser)
    evaluation_options(baseline_parser)
    baseline_parser.add_argument("--model", choices=["random-forest", "xgboost", "mlp"],
                                 required=True)
    baseline_parser.add_argument("--device", choices=["cpu", "cuda"])
    baseline_parser.add_argument("--jobs", type=int)
    baseline_parser.add_argument("--train-fraction", type=float, default=1.0)
    baseline_parser.add_argument("--load-model", type=Path)
    baseline_parser.add_argument("--max-samples", type=int, default=0)
    baseline_parser.add_argument("--rowwise", action="store_true")
    baseline_parser.set_defaults(function=command_baseline)

    api_parser = subparsers.add_parser("evaluate-api")
    dataset_options(api_parser)
    evaluation_options(api_parser)
    api_parser.add_argument("--base-url")
    api_parser.add_argument("--endpoint")
    api_parser.add_argument("--model")
    api_parser.add_argument("--max-samples", type=int)
    api_parser.add_argument("--server-pid", type=int)
    api_parser.add_argument("--server-startup-seconds", type=float)
    api_parser.add_argument("--checkpoint")
    api_parser.add_argument("--inference-device", choices=["cpu", "cuda"])
    api_parser.add_argument("--instruction", choices=["original", "short"], default="original")
    api_parser.add_argument("--descriptions", choices=["full", "none"], default="full")
    api_parser.set_defaults(function=command_evaluate_api)

    export_parser = subparsers.add_parser("export-kev")
    dataset_options(export_parser)
    export_parser.add_argument("--train-fraction", type=float, default=1.0)
    export_parser.set_defaults(function=command_export_kev)

    laya_parser = subparsers.add_parser("export-laya")
    dataset_options(laya_parser)
    laya_parser.add_argument("--train-fraction", type=float, default=1.0)
    laya_parser.set_defaults(function=command_export_laya)

    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--matched", action="store_true")
    compare_parser.add_argument("--target-fpr", type=float)
    compare_parser.add_argument("--validation-results")
    compare_parser.set_defaults(function=command_compare)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, "target_fpr", None) is not None and not args.validation_results:
        parser.error("--target-fpr requires --validation-results.")
    if getattr(args, "warmup", 0) < 0 or (getattr(args, "max_samples", 0) or 0) < 0:
        parser.error("--warmup and --max-samples must be nonnegative.")
    args.function(args)


if __name__ == "__main__":
    main()
