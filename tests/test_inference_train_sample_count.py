from types import SimpleNamespace

import pandas as pd

from otitenet.app.utils import (
    INFERENCE_TRAIN_SAMPLES_COLUMN,
    attach_inference_train_sample_count,
    attach_support_columns,
    canonical_dataset_path,
    dedupe_model_rows,
    inference_train_sample_count_from_path,
    repeat_from_model_row,
    support_label_from_model_row,
)
from otitenet.app.args import (
    _dataset_with_split_fallback,
    _filter_models_df_by_dataset,
)
from otitenet.app.pages import leaderboard


def test_counts_only_unique_inference_rows_used_for_training(tmp_path):
    dataset = tmp_path / "scenario"
    dataset.mkdir()
    pd.DataFrame([
        {"dataset": "inference", "name": "a.jpg", "group": "train"},
        {"dataset": "inference", "name": "a.jpg", "group": "train"},
        {"dataset": "inference", "name": "b.jpg", "group": "train"},
        {"dataset": "inference", "name": "c.jpg", "group": "valid"},
        {"dataset": "inference", "name": "d.jpg", "group": "test"},
        {"dataset": "historical", "name": "h.jpg", "group": "train"},
    ]).to_csv(dataset / "infos.csv", index=False)

    assert inference_train_sample_count_from_path(str(dataset)) == 2

    enriched = attach_inference_train_sample_count(pd.DataFrame([{"Dataset": str(dataset)}]))
    assert enriched.iloc[0][INFERENCE_TRAIN_SAMPLES_COLUMN] == 2


def test_missing_manifest_leaves_count_missing(tmp_path):
    value = inference_train_sample_count_from_path(str(tmp_path / "missing"))
    assert pd.isna(value)


def test_fraction_experiment_uses_inference_train_count_as_n_calibration(tmp_path):
    dataset = tmp_path / "inference_fraction_hist_v1_train0p5_seed42"
    dataset.mkdir()
    pd.DataFrame([
        {"dataset": "inference", "name": "a.jpg", "group": "train"},
        {"dataset": "inference", "name": "b.jpg", "group": "train"},
        {"dataset": "inference", "name": "c.jpg", "group": "valid"},
    ]).to_csv(dataset / "infos.csv", index=False)

    enriched = attach_inference_train_sample_count(pd.DataFrame([{
        "Dataset": str(dataset),
        "exp ID": "inference_fraction_hist_v1",
        "N_Calibration": 0,
        "n_calibration": 0,
        "n_cal": 0,
    }]))

    row = enriched.iloc[0]
    assert row[INFERENCE_TRAIN_SAMPLES_COLUMN] == 2
    assert row["N_Calibration"] == 2
    assert row["n_calibration"] == 2
    assert row["n_cal"] == 2


def test_task_inventory_extracts_support_and_repeat_from_repeated_holdout_path():
    row = {
        "Dataset": (
            "otite_ds_64/USA_patient_r5holdout_balanced_v2_20260828_"
            "r4_holdout1_train0p25_seed277"
        )
    }

    assert support_label_from_model_row(row) == "25%"
    assert repeat_from_model_row(row) == 4

    enriched = attach_support_columns(pd.DataFrame([row]))
    assert enriched.loc[0, "Support"] == "25%"
    assert enriched.loc[0, "Repeat"] == 4


def test_task_inventory_extracts_support_and_repeat_from_run_tag():
    row = {"exp ID": "PATIENT_R5HOLDOUT_SIAMESE_R5_CV1_P0p02_S278"}

    assert support_label_from_model_row(row) == "2%"
    assert repeat_from_model_row(row) == 5


def test_non_fraction_experiment_preserves_real_calibration_value(tmp_path):
    dataset = tmp_path / "ordinary_dataset"
    dataset.mkdir()
    pd.DataFrame([
        {"dataset": "inference", "name": "a.jpg", "group": "train"},
    ]).to_csv(dataset / "infos.csv", index=False)

    enriched = attach_inference_train_sample_count(pd.DataFrame([{
        "Dataset": str(dataset),
        "N_Calibration": 4,
        "n_calibration": 4,
    }]))

    assert enriched.iloc[0]["N_Calibration"] == 4
    assert enriched.iloc[0]["n_calibration"] == 4


def test_canonicalizes_host_encoded_dataset_paths():
    expected = "otite_ds_64/scenario"
    assert canonical_dataset_path(
        "home/simon/otitenet/data/otite_ds_64/scenario"
    ) == expected
    assert canonical_dataset_path(
        "/home/simon/otitenet/data/otite_ds_64/scenario"
    ) == expected
    assert canonical_dataset_path("data/otite_ds_64/scenario") == expected


def test_counts_samples_from_host_encoded_relative_path(tmp_path, monkeypatch):
    dataset = tmp_path / "data" / "otite_ds_64" / "scenario"
    dataset.mkdir(parents=True)
    pd.DataFrame([
        {"dataset": "inference", "name": "a.jpg", "group": "train"},
        {"dataset": "inference", "name": "b.jpg", "group": "train"},
        {"dataset": "inference", "name": "c.jpg", "group": "valid"},
    ]).to_csv(dataset / "infos.csv", index=False)
    monkeypatch.chdir(tmp_path)

    malformed = "home/simon/otitenet/data/otite_ds_64/scenario"
    assert inference_train_sample_count_from_path(malformed) == 2


def test_dataset_filter_prevents_fraction_cross_contamination():
    rows = pd.DataFrame([
        {
            "Dataset": "home/simon/otitenet/data/otite_ds_64/scenario_train0p25",
            "N_Calibration": 61,
        },
        {
            "Dataset": "home/simon/otitenet/data/otite_ds_64/scenario_train0p02",
            "N_Calibration": 5,
        },
    ])

    filtered = _filter_models_df_by_dataset(
        rows, "otite_ds_64/scenario_train0p25"
    )
    assert filtered["N_Calibration"].tolist() == [61]


def test_explicit_fraction_dataset_is_not_overwritten_by_generic_split_dataset():
    explicit = (
        "/home/simon/otitenet/data/otite_ds_64/"
        "USA_Turquie_Chili_GMFUNL_inference_fraction_hist_v2_train0p25_seed42"
    )
    inferred = "otite_ds_64/USA_Turquie_Chili_GMFUNL_inference"

    assert _dataset_with_split_fallback(explicit, inferred) == (
        "otite_ds_64/"
        "USA_Turquie_Chili_GMFUNL_inference_fraction_hist_v2_train0p25_seed42"
    )


def test_split_dataset_is_used_when_artifact_dataset_is_missing():
    inferred = "otite_ds_64/USA_Turquie_Chili_GMFUNL_inference"
    assert _dataset_with_split_fallback("", inferred) == inferred


def test_leaderboard_dataset_filter_matches_absolute_fresh_run_path(monkeypatch):
    selected = (
        "otite_ds_64/"
        "USA_Turquie_Chili_GMFUNL_inference_fraction_hist_v2_train0p25_seed42"
    )
    models = pd.DataFrame([
        {
            "Dataset": f"/home/simon/otitenet/data/{selected}",
            "N_Calibration": 61,
            "Source": "progress metrics",
        },
        {
            "Dataset": (
                "/home/simon/otitenet/data/otite_ds_64/"
                "USA_Turquie_Chili_GMFUNL_inference_fraction_hist_v2_train0p02_seed42"
            ),
            "N_Calibration": 5,
            "Source": "progress metrics",
        },
    ])
    monkeypatch.setattr(
        leaderboard,
        "st",
        SimpleNamespace(session_state={
            "sidebar_dataset_last_key": selected,
            "sidebar_data_source_toggle": "Database + Manifest (done jobs only)",
        }),
    )

    filtered = leaderboard._filter_models_df_by_sidebar_split(models)
    assert filtered["N_Calibration"].tolist() == [61]


def test_leaderboard_can_retain_all_sidebar_datasets_for_summary(monkeypatch):
    models = pd.DataFrame([
        {"Dataset": "otite_ds_64/fraction_train0p25", "Source": "progress metrics"},
        {"Dataset": "otite_ds_64/fraction_train0p02", "Source": "progress metrics"},
    ])
    monkeypatch.setattr(
        leaderboard,
        "st",
        SimpleNamespace(session_state={
            "sidebar_dataset_last_key": "otite_ds_64/fraction_train0p25",
            "sidebar_split_combo_key": "a selected split",
            "sidebar_data_source_toggle": "Database + Manifest (done jobs only)",
        }),
    )

    retained = leaderboard._filter_models_df_by_sidebar_split(
        models,
        include_split=False,
        include_dataset=False,
    )

    assert retained["Dataset"].tolist() == [
        "otite_ds_64/fraction_train0p25",
        "otite_ds_64/fraction_train0p02",
    ]


def test_fraction_summary_stays_within_active_task(monkeypatch):
    calls = []
    expected = pd.DataFrame([{"Task": "four_classes_220726"}])

    def fake_load(cursor, **kwargs):
        calls.append((cursor, kwargs))
        return expected

    monkeypatch.setattr(leaderboard, "load_best_models_table", fake_load)

    actual = leaderboard._load_fresh_score_comparison_models(
        "cursor",
        "four_classes_220726",
    )

    assert actual is expected
    assert calls == [("cursor", {
        "task": "four_classes_220726",
        "calibration_split": "valid",
        "include_sidebar_split": False,
        "include_sidebar_dataset": False,
    })]


def test_fraction_summary_requires_complete_saved_head_provenance():
    rows = pd.DataFrame([
        {
            "Valid MCC": 0.9,
            "Head": "",
            "Head Config": "",
            "Head N Aug": pd.NA,
            "Source": "progress metrics",
        },
        {
            "Valid MCC": 0.7,
            "Head": "Linear SVC",
            "Head Config": "baseline_linear_svc",
            "Head N Aug": 0,
            "Source": "database",
        },
        {
            "Valid MCC": 0.8,
            "Head": "KNN (k=1)",
            "Head Config": "1",
            "Head N Aug": 4,
            "Source": "database",
        },
        {
            "Valid MCC": 0.85,
            "Head": "KNN (k=5)",
            "Head Config": "5",
            "Head N Aug": pd.NA,
            "Source": "database",
        },
    ])

    retained = leaderboard._saved_head_model_rows(rows)

    assert retained["Valid MCC"].tolist() == [0.7, 0.8, 0.85]
    assert retained["Head N Aug"].tolist() == [0, 4, 0]


def test_saved_head_name_takes_precedence_over_original_mlp_config():
    row = pd.Series({
        "Head": "KNN (k=5)",
        "Head Config": "MLP",
        "Head N Aug": 0,
    })

    assert not leaderboard._is_mlp_head_row(row)


def test_fraction_summary_includes_train_zero_dataset():
    models = pd.DataFrame([
        {
            "Dataset": (
                "otite_ds_64/USA_Turquie_Chili_GMFUNL_"
                "inference_fraction_hist_v2_train0_seed42"
            ),
            "N_Calibration": 0,
            "valid_dataset": "inference",
            "test_dataset": "inference",
        },
        {
            "Dataset": (
                "otite_ds_64/USA_Turquie_Chili_GMFUNL_"
                "inference_fraction_hist_v2_train0p02_seed42"
            ),
            "N_Calibration": 5,
            "valid_dataset": "inference",
            "test_dataset": "inference",
        },
    ])

    retained = leaderboard._inference_fraction_model_rows(models, "0p0")

    assert retained["N_Calibration"].tolist() == [0]


def test_fraction_summary_accepts_repeated_holdout_paths_with_variable_counts():
    models = pd.DataFrame([
        {
            "Dataset": (
                "otite_ds_64/USA_patient_r5holdout_balanced_"
                "r1_holdout1_train0p5_seed274"
            ),
            "N_Calibration": 121,
            "valid_dataset": "inference",
            "test_dataset": "inference",
        },
        {
            "Dataset": (
                "otite_ds_64/USA_patient_r5holdout_balanced_"
                "r2_holdout1_train0p5_seed275"
            ),
            "N_Calibration": 122,
            "valid_dataset": "inference",
            "test_dataset": "inference",
        },
        {
            "Dataset": (
                "otite_ds_64/USA_patient_r5holdout_balanced_"
                "r2_holdout1_train0p25_seed275"
            ),
            "N_Calibration": 61,
            "valid_dataset": "inference",
            "test_dataset": "inference",
        },
    ])

    retained = leaderboard._inference_fraction_model_rows(models, "0p5")

    assert retained["N_Calibration"].tolist() == [121, 122]


def test_fraction_summary_does_not_mix_zero_and_half_fraction_runs():
    common = {
        "N_Calibration": 0,
        "valid_dataset": "inference",
        "test_dataset": "inference",
        "Valid MCC": 0.7,
        "Classif_Loss": "ce",
        "Dist_Fct": "cosine",
        "Head": "Linear SVC",
    }
    models = pd.DataFrame([
        {
            **common,
            "Dataset": (
                "otite_ds_64/USA_Turquie_Chili_GMFUNL_"
                "inference_fraction_hist_v2_train0_seed42"
            ),
            "Log Path": "logs/task/zero-run-uuid",
        },
        {
            **common,
            # Even an incorrectly recorded calibration count must not let a
            # half-fraction path leak into the zero-fraction result.
            "Dataset": (
                "otite_ds_64/USA_Turquie_Chili_GMFUNL_"
                "inference_fraction_hist_v2_train0p5_seed42"
            ),
            "Log Path": "logs/task/half-run-uuid",
        },
    ])

    retained = leaderboard._inference_fraction_model_rows(models, "0p0")

    assert retained["Log Path"].tolist() == ["logs/task/zero-run-uuid"]


def test_fraction_comparison_exposes_zero_training_count_and_source(monkeypatch):
    monkeypatch.setattr(leaderboard, "_find_project_artifact", lambda _name: None)
    models = pd.DataFrame([
        {
            "Dataset": (
                "otite_ds_64/USA_Turquie_Chili_GMFUNL_"
                "inference_fraction_hist_v2_train0_seed42"
            ),
            "N_Calibration": 0,
            "valid_dataset": "inference",
            "test_dataset": "inference",
            "Valid MCC": 0.7,
            "Classif_Loss": "ce",
            "Dist_Fct": "cosine",
            "Head": "Linear SVC",
            "Log Path": "logs/task/zero-run-uuid",
        }
    ])

    comparison = leaderboard._fresh_score_comparison_table(models)
    zero = comparison.loc[comparison["fraction"].eq("0p0")].iloc[0]

    assert zero["inference train images"] == 0
    assert zero["Siamese source"] == "zero-run-uui"


def test_companion_metrics_use_the_mcc_selected_winner(monkeypatch):
    monkeypatch.setattr(leaderboard, "_find_project_artifact", lambda _name: None)
    common = {
        "Dataset": (
            "otite_ds_64/USA_Turquie_Chili_GMFUNL_"
            "inference_fraction_hist_v2_train0p1_seed42"
        ),
        "N_Calibration": 24,
        "valid_dataset": "inference",
        "test_dataset": "inference",
        "Classif_Loss": "triplet",
        "Dist_Fct": "cosine",
        "Head": "Linear SVC",
    }
    models = pd.DataFrame([
        {
            **common,
            "Valid MCC": 0.9,
            "Valid AUC": 0.6,
            "Valid Recall NotNormal": 0.7,
            "Valid Recall Normal": 0.9,
            "Log Path": "logs/task/mcc-winner",
        },
        {
            **common,
            "Valid MCC": 0.8,
            "Valid AUC": 0.99,
            "Valid Recall NotNormal": 1.0,
            "Valid Recall Normal": 0.5,
            "Log Path": "logs/task/auc-winner",
        },
    ])

    auc = leaderboard._fresh_metric_comparison_table(
        models, "Valid AUC", "cnn_mlp_valid_auc"
    )
    sensitivity = leaderboard._fresh_metric_comparison_table(
        models, "Valid Recall NotNormal", "cnn_mlp_valid_sensitivity"
    )
    specificity = leaderboard._fresh_metric_comparison_table(
        models, "Valid Recall Normal", "cnn_mlp_valid_specificity"
    )
    auc_row = auc.loc[auc["fraction"].eq("0p1")].iloc[0]
    sensitivity_row = sensitivity.loc[sensitivity["fraction"].eq("0p1")].iloc[0]
    specificity_row = specificity.loc[specificity["fraction"].eq("0p1")].iloc[0]

    assert auc_row["Siamese"] == 0.6
    assert auc_row["Siamese source"] == "mcc-winner"
    assert sensitivity_row["Siamese"] == 0.7
    assert specificity_row["Siamese"] == 0.9


def test_auc_companion_metrics_use_the_auc_selected_winner(monkeypatch):
    monkeypatch.setattr(leaderboard, "_find_project_artifact", lambda _name: None)
    common = {
        "Dataset": (
            "otite_ds_64/USA_Turquie_Chili_GMFUNL_"
            "inference_fraction_hist_v2_train0p1_seed42"
        ),
        "N_Calibration": 24,
        "valid_dataset": "inference",
        "test_dataset": "inference",
        "Classif_Loss": "triplet",
        "Dist_Fct": "cosine",
        "Head": "Linear SVC",
    }
    models = pd.DataFrame([
        {
            **common,
            "Valid MCC": 0.9,
            "Valid AUC": 0.6,
            "Valid Recall NotNormal": 0.7,
            "Valid Recall Normal": 0.9,
            "Log Path": "logs/task/mcc-winner",
        },
        {
            **common,
            "Valid MCC": 0.8,
            "Valid AUC": 0.99,
            "Valid Recall NotNormal": 1.0,
            "Valid Recall Normal": 0.5,
            "Log Path": "logs/task/auc-winner",
        },
    ])

    auc = leaderboard._fresh_metric_comparison_table(
        models, "Valid AUC", None, selection_metric="Valid AUC"
    )
    sensitivity = leaderboard._fresh_metric_comparison_table(
        models, "Valid Recall NotNormal", None, selection_metric="Valid AUC"
    )
    specificity = leaderboard._fresh_metric_comparison_table(
        models, "Valid Recall Normal", None, selection_metric="Valid AUC"
    )
    auc_row = auc.loc[auc["fraction"].eq("0p1")].iloc[0]
    sensitivity_row = sensitivity.loc[sensitivity["fraction"].eq("0p1")].iloc[0]
    specificity_row = specificity.loc[specificity["fraction"].eq("0p1")].iloc[0]

    assert auc_row["Siamese"] == 0.99
    assert auc_row["Siamese source"] == "auc-winner"
    assert sensitivity_row["Siamese"] == 1.0
    assert sensitivity_row["Siamese source"] == "auc-winner"
    assert specificity_row["Siamese"] == 0.5


def test_companion_metrics_load_fresh_cnn_mlp_values(tmp_path, monkeypatch):
    source = tmp_path / "inference_fraction_best_by_architecture.csv"
    pd.DataFrame([
        {
            "fraction": "0p5",
            "cnn_mlp_best_mcc": 0.67,
            "cnn_mlp_valid_auc": float("nan"),
            "cnn_mlp_valid_sensitivity": 0.73,
            "cnn_mlp_valid_specificity": 0.95,
        }
    ]).to_csv(source, index=False)
    monkeypatch.setattr(leaderboard, "_find_project_artifact", lambda _name: source)

    sensitivity = leaderboard._fresh_metric_comparison_table(
        pd.DataFrame(), "Valid Recall NotNormal", "cnn_mlp_valid_sensitivity"
    )
    specificity = leaderboard._fresh_metric_comparison_table(
        pd.DataFrame(), "Valid Recall Normal", "cnn_mlp_valid_specificity"
    )
    sensitivity_row = sensitivity.loc[sensitivity["fraction"].eq("0p5")].iloc[0]
    specificity_row = specificity.loc[specificity["fraction"].eq("0p5")].iloc[0]

    assert sensitivity_row["CNN/MLP"] == 0.73
    assert specificity_row["CNN/MLP"] == 0.95


def test_legacy_cnn_mlp_csv_is_isolated_to_its_source_task(tmp_path, monkeypatch):
    source = tmp_path / "inference_fraction_best_by_architecture.csv"
    pd.DataFrame([
        {
            "fraction": "0p5",
            "cnn_mlp_best_mcc": 0.67,
            "cnn_mlp_valid_sensitivity": 0.73,
        }
    ]).to_csv(source, index=False)
    monkeypatch.setattr(leaderboard, "_find_project_artifact", lambda _name: source)

    legacy = leaderboard._fresh_metric_comparison_table(
        pd.DataFrame(),
        "Valid MCC",
        "cnn_mlp_best_mcc",
        task="four_classes_220818",
    )
    task_local_models = pd.DataFrame([
        {
            "Dataset": (
                "otite_ds_64/USA_Turquie_Chili_GMFUNL_"
                "patient_r5cv5_20260828_r1_cv1_train0p5_seed42"
            ),
            "N_Calibration": 122,
            "valid_dataset": "inference",
            "test_dataset": "inference",
            "Classif_Loss": "triplet",
            "Dist_Fct": "cosine",
            "Valid MCC": 0.4,
            "Log Path": "logs/four_classes_082826_r5cv5/local-siamese",
        }
    ])
    repeated_cv = leaderboard._fresh_metric_comparison_table(
        task_local_models,
        "Valid MCC",
        "cnn_mlp_best_mcc",
        task="four_classes_082826_r5cv5",
    )

    assert legacy.loc[legacy["fraction"].eq("0p5"), "CNN/MLP"].iloc[0] == 0.67
    assert pd.isna(
        repeated_cv.loc[repeated_cv["fraction"].eq("0p5"), "CNN/MLP"].iloc[0]
    )


def test_cached_head_n_aug_replaces_stale_registry_value(monkeypatch):
    monkeypatch.setattr(
        leaderboard,
        "best_cached_head_metrics_for_model_row",
        lambda _row: {
            "Config": "protot_kmeans_4",
            "Head": "Prototype: KMEANS (n_comp=4)",
            "Head N Aug": 0,
            "Valid MCC": 0.742611,
        },
    )
    monkeypatch.setattr(leaderboard, "_recent_trained_heads_for_model", lambda _row: [])
    models = pd.DataFrame([
        {
            "Log Path": "logs/task/run-uuid",
            "Head": "RBF SVC",
            "Head Config": "baseline_rbf_svc",
            "Head N Aug": 2,
            "MCC": 0.712388,
            "Valid MCC": 0.712388,
        }
    ])

    enriched = leaderboard._attach_metrics(models)

    assert enriched.loc[0, "Valid MCC"] == 0.742611
    assert enriched.loc[0, "Head N Aug"] == 0


def test_progress_row_adds_matching_cached_class_metrics_without_reselection(monkeypatch):
    monkeypatch.setattr(
        leaderboard,
        "best_cached_head_metrics_for_model_row",
        lambda _row: {
            "Config": "protot_kmeans_5",
            "Valid MCC": 0.69,
            "Valid Recall NotNormal": 0.8,
            "Valid Recall Normal": 0.92,
        },
    )
    monkeypatch.setattr(leaderboard, "_recent_trained_heads_for_model", lambda _row: [])
    models = pd.DataFrame([
        {
            "Source": "progress metrics",
            "MCC": 0.69,
            "Valid MCC": 0.69,
            "Head": "Prototype: KMEANS (n_comp=5)",
            "Head Config": "protot_kmeans_5",
        }
    ])

    enriched = leaderboard._attach_metrics(models)

    assert enriched.loc[0, "Valid MCC"] == 0.69
    assert enriched.loc[0, "Head"] == "Prototype: KMEANS (n_comp=5)"
    assert enriched.loc[0, "Valid Recall NotNormal"] == 0.8
    assert enriched.loc[0, "Valid Recall Normal"] == 0.92


def test_completed_runs_metrics_overlay_refreshes_saved_head(tmp_path, monkeypatch):
    completed = pd.DataFrame([
        {
            "task": "four_classes_220818",
            "uuid": "run-1",
            "variant": "",
            "valid_mcc": 0.689798,
            "best_head_config": "16",
            "best_head_name": "KNN (k=16)",
            "best_head_n_aug": 2,
        }
    ])
    completed.to_csv(tmp_path / "completed_runs_metrics.csv", index=False)
    monkeypatch.setattr(leaderboard, "_leaderboard_project_root", lambda: tmp_path)
    models = pd.DataFrame([
        {
            "Artifact ID": "run-1",
            "Valid MCC": 0.5,
            "Head": "Linear SVC",
            "Head Config": "baseline_linear_svc",
            "Head N Aug": 0,
        }
    ])

    refreshed = leaderboard._overlay_completed_head_metrics(
        models, "four_classes_220818"
    )

    assert refreshed.loc[0, "Valid MCC"] == 0.689798
    assert refreshed.loc[0, "Head"] == "KNN (k=16)"
    assert refreshed.loc[0, "Head N Aug"] == 2


def test_progress_metrics_resolves_cnn_comparison_variant(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = (
        tmp_path / "logs" / "four_classes_220818" / "cnn_mlp_compare"
        / "INF_FRAC_FRESH_CNN_MLP_P0p1_S42" / "trial-uuid"
    )
    (run / "cnn_transfer").mkdir(parents=True)
    row = pd.Series({
        "uuid": "trial-uuid",
        "run_tag": "INF_FRAC_FRESH_CNN_MLP_P0p1_S42",
        "variant": "cnn_transfer",
    })

    source, model_dir, artifact_id = leaderboard._progress_metrics_artifact_paths(
        "four_classes_220818", row
    )

    assert source.endswith("/INF_FRAC_FRESH_CNN_MLP_P0p1_S42/trial-uuid")
    assert model_dir.endswith("/trial-uuid/cnn_transfer")
    assert artifact_id == "trial-uuid:cnn_transfer"


def test_quick_selection_dedupe_preserves_distinct_trial_artifacts():
    rows = pd.DataFrame([
        {"Artifact ID": "trial-a:cnn_transfer", "Model Name": "resnet18", "MCC": 0.5},
        {"Artifact ID": "trial-b:cnn_transfer", "Model Name": "resnet18", "MCC": 0.4},
        {"Artifact ID": "trial-a:cnn_transfer", "Model Name": "resnet18", "MCC": 0.5},
    ])

    retained = dedupe_model_rows(rows, ["Artifact ID", "Model Name"], sort_col="MCC")

    assert retained["Artifact ID"].tolist() == [
        "trial-a:cnn_transfer",
        "trial-b:cnn_transfer",
    ]


def test_siamese_summary_falls_back_to_original_head_and_zero_n_aug(monkeypatch):
    monkeypatch.setattr(
        leaderboard,
        "top_models_head_label",
        lambda row, args: "Linear SVC",
    )
    row = pd.Series({
        "Head": "",
        "Head Config": "",
        "Head N Aug": pd.NA,
        "Log Path": "logs/four_classes_220726/example",
    })

    head, n_aug = leaderboard._siamese_head_and_n_aug(row)

    assert head == "Linear SVC"
    assert n_aug == 0
