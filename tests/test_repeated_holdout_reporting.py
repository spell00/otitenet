import json
import sys

import pandas as pd

from scripts.paper.collect_repeated_cv_results import (
    architecture_for_candidate,
    completed_scenario_tags,
    head_for_candidate,
    main as collect_repeated_cv_main,
)
from otitenet.app.pages.leaderboard import (
    _repeated_holdout_display,
    _saved_head_repeated_holdout_summary,
)
from otitenet.app.utils import fold_from_model_row


def _model_row(repeat, support, classif_loss, dist_fct, head, valid_mcc, test_mcc):
    token = str(support).replace(".", "p")
    return {
        "Model ID": repeat,
        "Model Name": "resnet18",
        "Dataset": f"otite_ds_64/example_r{repeat}_holdout1_train{token}_seed27{repeat}",
        "Classif_Loss": classif_loss,
        "Dist_Fct": dist_fct,
        "Head": head,
        "Head Config": "baseline_linear_svc" if head == "Linear SVC" else "3",
        "Head N Aug": 0,
        "Inference Train Samples": int(243 * support),
        "Valid MCC": valid_mcc,
        "Test MCC": test_mcc,
        "Valid AUC": 0.8,
        "Test AUC": 0.7,
        "Test Recall NotNormal": 0.6,
        "Test Recall Normal": 0.9,
        "Source Run Path": f"logs/task/run-{repeat}",
    }


def test_collector_uses_app_architecture_contract_and_records_original_head():
    metadata = {"optimized_params": {"classif_loss": "ce", "dist_fct": "none"}}
    params = {"siamese_inference": "linearsvc"}
    architecture = architecture_for_candidate("SIAMESE", metadata, params)
    assert architecture == "cnn_head"
    assert head_for_candidate(architecture, metadata, params) == "Linear SVC"
    assert architecture_for_candidate("CNN_MLP", metadata, params) == "cnn_mlp"
    assert head_for_candidate("cnn_mlp", metadata, params) == "MLP"


def test_collector_only_treats_catalog_completed_scenarios_as_complete(tmp_path):
    output = tmp_path / "partial_audit"
    output.mkdir()
    run = tmp_path / "run_20260831"
    run.mkdir()
    pd.DataFrame(
        [
            {"run_tag": "repeat_4", "status": "completed"},
            {"run_tag": "repeat_5", "status": "running"},
        ]
    ).to_csv(run / "run_catalog.csv", index=False)
    assert completed_scenario_tags(output) == {"repeat_4"}


def test_saved_heads_are_selected_per_repeat_and_keep_head_provenance():
    models = pd.DataFrame(
        [
            _model_row(1, 0.5, "ce", "none", "KNN (k=3)", 0.60, 0.30),
            _model_row(1, 0.5, "ce", "none", "Linear SVC", 0.70, 0.20),
            _model_row(2, 0.5, "ce", "none", "KNN (k=5)", 0.65, 0.40),
        ]
    )
    summary = _saved_head_repeated_holdout_summary(models, expected_repeats=5)
    row = summary[
        summary["architecture"].eq("cnn_head")
        & summary["fraction"].eq("0p5")
        & summary["selection_metric"].eq("mcc")
    ].iloc[0]
    assert row["n_repeats"] == 2
    assert json.loads(row["missing_repeat_ids"]) == [3, 4, 5]
    assert json.loads(row["head_by_repeat"]) == {
        "R1": "Linear SVC",
        "R2": "KNN (k=5)",
    }
    assert json.loads(row["valid_mcc_scores"]) == [0.7, 0.65]
    assert json.loads(row["test_mcc_scores"]) == [0.2, 0.4]
    assert json.loads(row["fold_ids"]) == ["R1F1", "R2F1"]
    assert json.loads(row["valid_mcc_fold_scores"]) == [0.7, 0.65]
    assert json.loads(row["test_mcc_fold_scores"]) == [0.2, 0.4]

    display = _repeated_holdout_display(summary)
    displayed = display[
        display["Architecture"].eq("CNN/head")
        & display["Support"].eq("50%")
        & display["Selected by"].eq("MCC")
    ].iloc[0]
    assert displayed["Repeat coverage"] == "2/5"
    assert displayed["Status"] == "Partial / pending"
    assert pd.isna(displayed["Validation MCC mean"])
    assert pd.isna(displayed["Test MCC mean"])
    assert pd.isna(displayed["Validation MCC fold mean"])
    assert displayed["Validation MCC fold array"] == "[0.7, 0.65]"


def test_fold_provenance_supports_cv_and_holdout_artifact_names():
    assert fold_from_model_row({"Source Run Path": "logs/EXP_R2_CV4_P0p5_S43"}) == 4
    assert fold_from_model_row({"Dataset": "data/example_r3_holdout2_train0p5_seed44"}) == 2


def test_collector_writes_fold_arrays_and_only_aggregate_confusion_matrix(tmp_path, monkeypatch):
    logs_root = tmp_path / "logs"
    task_root = logs_root / "task"
    for fold, test_rows in (
        (
            1,
            [
                {"name": "001-D-a.png", "label": "Normal", "pred": "Normal"},
                {"name": "002-D-b.png", "label": "NotNormal", "pred": "NotNormal"},
            ],
        ),
        (
            2,
            [
                {"name": "003-D-c.png", "label": "Normal", "pred": "NotNormal"},
                {"name": "004-D-d.png", "label": "NotNormal", "pred": "NotNormal"},
            ],
        ),
    ):
        candidate = task_root / f"candidate_{fold}"
        candidate.mkdir(parents=True)
        pd.DataFrame(test_rows).to_csv(candidate / "test_predictions.csv", index=False)
        pd.DataFrame(
            [
                {"name": f"10{fold}-D-v1.png", "label": "Normal", "pred": "Normal"},
                {"name": f"20{fold}-D-v2.png", "label": "NotNormal", "pred": "NotNormal"},
            ]
        ).to_csv(candidate / "valid_predictions.csv", index=False)
        (candidate / "run_metadata.json").write_text(
            json.dumps(
                {
                    "params": {
                        "run_tag": f"EXPERIMENT_SIAMESE_R1_CV{fold}_P0p5_S42",
                        "n_calibration": 5,
                        "siamese_inference": "knn",
                    }
                }
            )
        )

    output = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_repeated_cv_results.py",
            "--task", "task",
            "--logs-root", str(logs_root),
            "--output", str(output),
            "--bootstrap", "0",
        ],
    )
    assert collect_repeated_cv_main() == 0

    summary = pd.read_csv(output / "summary_scores.csv")
    row = summary.iloc[0]
    assert json.loads(row["fold_ids"]) == ["R1F1", "R1F2"]
    assert len(json.loads(row["test_mcc_fold_scores"])) == 2
    assert row["n_fold_evaluations"] == 2

    csv_matrices = sorted((output / "confusion_matrices").glob("*.csv"))
    assert len(csv_matrices) == 1
    assert csv_matrices[0].name.endswith("_aggregate.csv")
    assert not list((output / "confusion_matrices").glob("*_repeat*"))
