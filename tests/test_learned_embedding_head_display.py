import math
import pickle
from argparse import Namespace
import pandas as pd

from otitenet.app import utils
from otitenet.app.services.embedding_optimization_service import args_from_model_row


def test_confusion_matrix_selector_keeps_all_heads_for_same_model():
    from otitenet.app.pages.learned_embedding import _confusion_matrix_head_rows

    heads = pd.DataFrame(
        [
            {"Model ID": 3980, "Head": "Ridge Classifier", "Valid MCC": 0.5715},
            {"Model ID": 3980, "Head": "KNN k=7", "Valid MCC": 0.6220},
            {"Model ID": 3980, "Head": "Linear SVC", "Valid MCC": 0.5900},
        ]
    )

    rows = _confusion_matrix_head_rows(heads)

    assert rows["Head"].tolist() == [
        "KNN k=7",
        "Linear SVC",
        "Ridge Classifier",
    ]
    assert rows["Model ID"].tolist() == [3980, 3980, 3980]


def test_confusion_matrix_rows_can_be_ranked_by_valid_auc():
    from otitenet.app.pages.learned_embedding import _confusion_matrix_head_rows

    heads = pd.DataFrame(
        [
            {"Model ID": 1, "Head": "MCC winner", "Valid MCC": 0.8, "Valid AUC": 0.7},
            {"Model ID": 1, "Head": "AUC winner", "Valid MCC": 0.6, "Valid AUC": 0.9},
        ]
    )

    rows = _confusion_matrix_head_rows(heads, "Valid AUC")

    assert rows["Head"].tolist() == ["AUC winner", "MCC winner"]


def test_confusion_matrix_models_rank_by_each_models_best_head():
    from otitenet.app.pages.learned_embedding import _confusion_matrix_model_rows

    heads = pd.DataFrame(
        [
            {"Model ID": 10, "Head": "KNN", "Valid MCC": 0.65, "Valid AUC": 0.95},
            {"Model ID": 20, "Head": "Ridge", "Valid MCC": 0.80, "Valid AUC": 0.75},
            {"Model ID": 10, "Head": "SVC", "Valid MCC": 0.70, "Valid AUC": 0.85},
        ]
    )

    by_mcc = _confusion_matrix_model_rows(heads, "Valid MCC")
    by_auc = _confusion_matrix_model_rows(heads, "Valid AUC")

    assert by_mcc["Model ID"].tolist() == [20, 10]
    assert by_mcc["Head"].tolist() == ["Ridge", "SVC"]
    assert by_auc["Model ID"].tolist() == [10, 20]
    assert by_auc["Head"].tolist() == ["KNN", "Ridge"]


def test_cross_validated_heads_select_within_fold_and_sum_confusion_counts():
    from otitenet.app.pages.learned_embedding import (
        _aggregate_confusion_matrices,
        _cross_validated_head_summary,
        _cross_validation_head_winners,
        _has_cross_validated_heads,
    )

    rows = pd.DataFrame(
        [
            {
                "Model ID": 11,
                "Architecture": "Siamese",
                "Task": "four_classes_220726",
                "Source Run Path": "logs/EXP_SIAMESE_R1_CV1_P0p5_S42/a",
                "Head": "loser",
                "Valid MCC": 0.4,
                "Test MCC": 0.3,
                "Valid Confusion Matrix": [[1, 1], [0, 2]],
                "Valid Confusion Labels": ["Normal", "NotNormal"],
                "Test Confusion Matrix": [[1, 0], [1, 2]],
                "Test Confusion Labels": ["Normal", "NotNormal"],
            },
            {
                "Model ID": 12,
                "Architecture": "Siamese",
                "Task": "four_classes_220726",
                "Source Run Path": "logs/EXP_SIAMESE_R1_CV1_P0p5_S42/b",
                "Head": "winner fold 1",
                "Valid MCC": 0.8,
                "Test MCC": 0.6,
                "Valid Confusion Matrix": [[3, 1], [0, 4]],
                "Valid Confusion Labels": ["Normal", "NotNormal"],
                "Test Confusion Matrix": [[2, 1], [1, 4]],
                "Test Confusion Labels": ["Normal", "NotNormal"],
            },
            {
                "Model ID": 21,
                "Architecture": "Siamese",
                "Task": "four_classes_220726",
                "Source Run Path": "logs/EXP_SIAMESE_R1_CV2_P0p5_S42/c",
                "Head": "winner fold 2",
                "Valid MCC": 0.7,
                "Test MCC": 0.5,
                "Valid Confusion Matrix": [[4, 0], [1, 3]],
                "Valid Confusion Labels": ["Normal", "NotNormal"],
                "Test Confusion Matrix": [[3, 0], [2, 3]],
                "Test Confusion Labels": ["Normal", "NotNormal"],
            },
        ]
    )

    assert _has_cross_validated_heads(rows)
    winners = _cross_validation_head_winners(rows, "Valid MCC")
    assert winners["Head"].tolist() == ["winner fold 1", "winner fold 2"]

    matrix, labels, used = _aggregate_confusion_matrices(
        winners, "Test Confusion Matrix", "Test Confusion Labels"
    )
    assert labels == ["Normal", "NotNormal"]
    assert used == 2
    assert matrix.tolist() == [[5, 1], [3, 7]]

    summary = _cross_validated_head_summary(winners)
    assert summary.iloc[0]["Fold IDs"] == ["R1F1", "R1F2"]
    assert summary.iloc[0]["Test MCC array"] == [0.6, 0.5]


def test_best_display_classifier_heads_keeps_every_trained_head():
    rows = [
        {"Model ID": 1, "N Aug": 0, "Family": "knn", "Classifier": "KNN", "Config": "1", "Valid MCC": 0.50},
        {"Model ID": 1, "N Aug": 0, "Family": "knn", "Classifier": "KNN", "Config": "5", "Valid MCC": 0.70},
        {"Model ID": 1, "N Aug": 0, "Family": "gmm", "Classifier": "GMM prototypes", "Config": "protot_gmm_2", "Valid MCC": 0.65},
        {"Model ID": 1, "N Aug": 0, "Family": "logreg", "Classifier": "Logistic Regression", "Config": "baseline_logreg", "Valid MCC": 0.60},
        {"Model ID": 1, "N Aug": 1, "Family": "knn", "Classifier": "KNN", "Config": "3", "Valid MCC": 0.55},
    ]

    out = utils.best_display_classifier_heads(rows)

    assert len(out) == 5
    assert {(row["N Aug"], row["Family"], row["Config"]) for row in out} == {
        (0, "knn", "1"),
        (0, "knn", "5"),
        (0, "gmm", "protot_gmm_2"),
        (0, "logreg", "baseline_logreg"),
        (1, "knn", "3"),
    }


def test_model_selection_key_distinguishes_optuna_trial_artifacts():
    common = {
        "Model Name": "resnet18",
        "NSize": 224,
        "Classif_Loss": "ce",
        "DLoss": "no",
        "train_datasets": "from_infos_csv",
        "valid_dataset": "from_infos_csv",
        "test_dataset": "from_infos_csv",
    }

    key_1 = utils._make_model_selection_key({**common, "Artifact ID": "trial-uuid-1", "Trial": 1})
    key_2 = utils._make_model_selection_key({**common, "Artifact ID": "trial-uuid-2", "Trial": 2})

    assert key_1 != key_2
    assert "artifact:trial-uuid-1" in key_1
    assert "artifact:trial-uuid-2" in key_2


def test_enumerate_classification_heads_exposes_knn_prototype_and_baseline(monkeypatch):
    cache = {
        0: {
            "head_cache_version": 2,
            "knn": {
                "mcc_per_k": [
                    {"k": 1, "valid_mcc": 0.40, "test_mcc": 0.41, "valid_auc": 0.70, "test_auc": 0.71},
                    {"k": 3, "valid_mcc": 0.62, "test_mcc": 0.60, "valid_auc": 0.78, "test_auc": 0.77},
                ],
            },
            "prototypes": {
                "gmm": {
                    "best_mcc": 0.61,
                    "best_n_components": 2,
                    "train_mcc": 0.70,
                    "test_mcc": 0.64,
                    "valid_auc": 0.80,
                    "test_auc": 0.79,
                },
            },
            "baselines": {
                "logreg": {
                    "mcc": 0.58,
                    "train_mcc": 0.59,
                    "test_mcc": 0.57,
                    "valid_auc": 0.75,
                    "test_auc": 0.74,
                },
            },
        }
    }
    monkeypatch.setattr(utils, "load_optimization_cache_dict", lambda _args: cache)

    heads = utils.enumerate_classification_heads(object(), include_all_n_aug=True)
    by_config = {head["config"]: head for head in heads}

    assert {"1", "3", "protot_gmm_2", "baseline_logreg"}.issubset(by_config)
    assert by_config["3"]["n_aug"] == 0
    assert by_config["3"]["test_mcc"] == 0.60
    assert by_config["protot_gmm_2"]["head_cache_version"] == 2
    assert math.isclose(by_config["baseline_logreg"]["valid_auc"], 0.75)


def test_split_aware_head_enumeration_falls_back_to_legacy_cache_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = Namespace(
        task="notNormal",
        model_name="resnet18",
        path="data/otite_ds_64",
        new_size=224,
        fgsm="0",
        n_calibration="0",
        classif_loss="triplet",
        dloss="triplet",
        prototypes_to_use="class",
        n_positives="1",
        n_negatives="1",
        prototype_strategy="mean",
        prototype_components=1,
        normalize="yes",
        dist_fct="cosine",
        n_neighbors=3,
        train_datasets="train_a,train_b",
        valid_dataset="valid_a",
        test_dataset="test_a",
        split_config_in_path=True,
        _split_config_in_path=True,
    )
    cache_path = (
        tmp_path
        / "logs/best_models/notNormal/resnet18/otite_ds_64"
        / "nsize224/fgsm0/ncal0/triplet/triplet/prototypes_class"
        / "npos1/nneg1/protoagg_mean_1/normyes/knn_optimization_cache.pkl"
    )
    cache_path.parent.mkdir(parents=True)
    with cache_path.open("wb") as f:
        pickle.dump(
            {
                0: {
                    "knn": {"mcc_per_k": [{"k": 3, "valid_mcc": 0.61}]},
                    "best_k": 3,
                    "best_mcc": 0.61,
                }
            },
            f,
        )

    heads = utils.enumerate_classification_heads(args)

    assert [head["config"] for head in heads] == ["3"]


def test_args_from_model_row_preserves_protoagg_cache_path_params():
    base_args = Namespace(
        task="otitis_four_class",
        model_name="resnet18",
        new_size=224,
        fgsm="0",
        n_calibration="0",
        classif_loss="arcface",
        dloss="inverseTriplet",
        prototypes_to_use="class",
        n_positives=1,
        n_negatives=1,
        n_neighbors=2,
        normalize="yes",
        dist_fct="cosine",
        prototype_strategy="mean",
        prototype_components=1,
        path="./data/otite_ds_64",
    )
    row = {
        "Log Path": (
            "logs/best_models/otitis_four_class/resnet18/otite_ds_64/"
            "nsize224/fgsm0/ncal0/arcface/inverseTriplet/prototypes_class/"
            "npos1/nneg1/protoagg_gmm_2/normyes/dist_cosine/knn2"
        )
    }

    args = args_from_model_row(base_args, row)

    assert args.task == "otitis_four_class"
    assert args.model_name == "resnet18"
    assert args.path == "data/otite_ds_64"
    assert args.classif_loss == "arcface"
    assert args.dloss == "inverseTriplet"
    assert args.prototypes_to_use == "class"
    assert args.prototype_strategy == "gmm"
    assert int(args.prototype_components) == 2
    assert args.dist_fct == "cosine"
    assert int(args.n_neighbors) == 2


def test_multiclass_auc_uses_classes_present_in_split():
    from otitenet.app.pages.learned_embedding import _evaluate_auc_from_scores

    y_true = [0, 1, 2, 0, 1, 2]
    scores = [
        [0.80, 0.10, 0.08, 0.02],
        [0.10, 0.75, 0.10, 0.05],
        [0.05, 0.15, 0.75, 0.05],
        [0.70, 0.15, 0.10, 0.05],
        [0.15, 0.70, 0.10, 0.05],
        [0.05, 0.10, 0.80, 0.05],
    ]

    auc = _evaluate_auc_from_scores(y_true, scores, classes=[0, 1, 2, 3])

    assert not math.isnan(auc)
    assert auc > 0.95


def test_class_count_mismatch_errors_are_detected_without_traceback():
    from otitenet.app.pages.learned_embedding import (
        _extract_model_path_from_error,
        _is_class_count_mismatch_error,
    )

    exc = RuntimeError(
        "Model/task class-count mismatch while loading checkpoint. "
        "checkpoint_n_cats=2, dataset_n_cats=4, "
        "model_path=logs/best_models/otitis_four_class/resnet50/model.pth."
    )

    assert _is_class_count_mismatch_error(exc)
    assert _extract_model_path_from_error(exc) == "logs/best_models/otitis_four_class/resnet50/model.pth"


def test_training_label_omits_missing_model_number():
    from otitenet.app.pages.learned_embedding import _model_training_label

    args = Namespace(model_name="resnet18")
    label = _model_training_label({"Model ID": 757, "Model Name": "resnet18", "#": None}, args, 0)

    assert "#None" not in label
    assert "model ID 757" in label
    assert "n_aug=0" in label


def test_normalized_embedding_head_rows_include_n_calibration():
    from otitenet.app.pages.learned_embedding import _normalize_head_entry

    row = _normalize_head_entry(
        {"config": "baseline_ridge", "valid_mcc": 0.42, "n_aug": 0},
        {"Model ID": 1, "Model Name": "resnet18"},
        model_args=Namespace(task="otitis_four_class", n_calibration=4),
    )

    assert row["n_calibration"] == 4
    assert row["N_Calibration"] == 4


def test_normalized_embedding_head_rows_preserve_cv_provenance():
    from otitenet.app.pages.learned_embedding import (
        _cross_validation_head_winners,
        _normalize_head_entry,
    )

    normalized = []
    for fold in (1, 2):
        normalized.append(
            _normalize_head_entry(
                {
                    "config": "baseline_ridge",
                    "valid_mcc": 0.4 + fold / 10,
                    "test_mcc": 0.3 + fold / 10,
                    "n_aug": 0,
                },
                {
                    "Model ID": fold,
                    "Model Name": "resnet18",
                    "Task": "task",
                    "run_tag": f"EXPERIMENT_SIAMESE_R1_CV{fold}_P0p5_S42",
                    "Dataset": f"data/example_r1_cv{fold}_train0p5_seed42",
                },
                model_args=Namespace(task="task", n_calibration=5),
            )
        )

    assert normalized[0]["run_tag"].endswith("R1_CV1_P0p5_S42")
    assert normalized[0]["Dataset"].endswith("r1_cv1_train0p5_seed42")
    winners = _cross_validation_head_winners(pd.DataFrame(normalized), "Valid MCC")
    identities = winners[["_cv_repeat", "_cv_fold"]].sort_values(
        ["_cv_repeat", "_cv_fold"]
    )
    assert identities.values.tolist() == [[1, 1], [1, 2]]


def test_original_cnn_mlp_head_fills_fold_without_recalculated_cache():
    from otitenet.app.pages.learned_embedding import (
        _cross_validated_head_summary,
        _cross_validation_head_winners,
        _normalize_head_entry,
        _original_model_head_row,
    )

    originals = []
    model_rows = []
    for repeat in (1, 2):
        model = {
            "Model ID": repeat,
            "Model Name": "resnet18",
            "Task": "task",
            "classif_loss": "ce",
            "dist_fct": "none",
            "run_tag": f"EXPERIMENT_CNN_MLP_R{repeat}_CV1_P0p0_S4{repeat}",
            "valid_mcc": 0.5 + repeat / 10,
            "test_mcc": 0.4 + repeat / 10,
        }
        model_rows.append(model)
        originals.append(_original_model_head_row(model, Namespace(task="task")))

    recalculated = _normalize_head_entry(
        {
            "config": "baseline_ridge",
            "label": "Ridge Classifier",
            "valid_mcc": 0.75,
            "test_mcc": 0.65,
            "n_aug": 0,
        },
        model_rows[0],
        Namespace(task="task"),
    )
    winners = _cross_validation_head_winners(
        pd.DataFrame([*originals, recalculated]), "Valid MCC"
    ).sort_values(["_cv_repeat", "_cv_fold"])

    assert originals[0]["Head"] == "Original head: MLP"
    assert originals[0]["Head Origin"] == "Original model head"
    assert winners["Head"].tolist() == ["Ridge Classifier", "Original head: MLP"]
    assert winners["_cv_support"].tolist() == ["0%", "0%"]
    summary = _cross_validated_head_summary(winners).iloc[0]
    assert summary["Fold evaluations"] == 2
    assert "Original head: MLP" in summary["Selected head names"]
    assert any("Original model head" in value for value in summary["Head by fold"])


def test_knn_head_progress_reports_each_head():
    from otitenet.app.pages.learned_embedding import _compute_knn_heads

    seen = []
    X_train = [[0.0], [1.0], [2.0], [3.0]]
    y_train = [0, 0, 1, 1]
    X_valid = [[0.1], [2.9]]
    y_valid = [0, 1]

    _compute_knn_heads(
        X_train,
        y_train,
        X_valid,
        y_valid,
        [1, 2, 3],
        on_head_start=seen.append,
    )

    assert seen == ["KNN k=1", "KNN k=2", "KNN k=3"]
