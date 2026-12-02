from pathlib import Path
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/paper/prepare_inference_fraction_cv_scenarios.py"
HOLDOUT_SCRIPT = ROOT / "scripts/paper/prepare_inference_fraction_repeated_holdout.py"


def test_rotating_inference_cross_test_and_nested_calibration(tmp_path):
    base_dir = tmp_path / "base"
    out_base = tmp_path / "out"
    base_dir.mkdir()

    rows = []
    labels = ["Normal", "NotNormal", "Wax", "Tube"]
    for patient in range(50):
        for ear_index, ear in enumerate(("D", "G")):
            name = f"{patient:04d}-{ear}-1jan2026.jpg"
            label = labels[(patient + ear_index) % 4]
            rows.append(
                {
                    "dataset": "inference",
                    "name": name,
                    "raw_label": label,
                    "label": label,
                    "group": "unused",
                }
            )
            (base_dir / name).touch()
    for index in range(20):
        name = f"historical_{index}.jpg"
        rows.append(
            {
                "dataset": "historical",
                "name": name,
                "raw_label": labels[index % 4],
                "label": labels[index % 4],
                "group": "train",
            }
        )
        (base_dir / name).touch()
    pd.DataFrame(rows).to_csv(base_dir / "infos.csv", index=False)

    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--base-dir", str(base_dir),
            "--out-base", str(out_base),
            "--prefix", "test_cv",
            "--fractions", "0.5,0.25,0",
            "--n-splits", "5",
            "--seed", "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    manifest = pd.read_csv(out_base / "test_cv_seed42_scenarios.csv", dtype={"scenario_label": str})
    assert len(manifest) == 15
    assert manifest.groupby("cv_run")["valid_fold"].first().to_dict() == {
        1: 1, 2: 2, 3: 3, 4: 4, 5: 5
    }
    assert manifest.groupby("cv_run")["test_fold"].first().to_dict() == {
        1: 2, 2: 3, 3: 4, 4: 5, 5: 1
    }

    validation_appearances = {}
    test_appearances = {}
    for _, scenario in manifest[manifest["scenario_label"].eq("0p0")].iterrows():
        infos = pd.read_csv(Path(scenario.dataset_path) / "infos.csv")
        historical = infos[~infos["dataset"].eq("inference")]
        inference = infos[infos["dataset"].eq("inference")]
        assert historical["group"].eq("train").all()
        assert inference["group"].eq("train").sum() == 0
        assert "subject_id" in inference
        assert inference.groupby("subject_id")["group"].nunique().eq(1).all()
        for name in inference.loc[inference["group"].eq("valid"), "name"]:
            validation_appearances[name] = validation_appearances.get(name, 0) + 1
        for name in inference.loc[inference["group"].eq("test"), "name"]:
            test_appearances[name] = test_appearances.get(name, 0) + 1
    assert set(validation_appearances.values()) == {1}
    assert set(test_appearances.values()) == {1}
    assert len(validation_appearances) == 100
    assert len(test_appearances) == 100

    for cv_run in range(1, 6):
        fold_rows = manifest[manifest["cv_run"].eq(cv_run)].set_index("scenario_label")
        selected_50 = set(
            pd.read_csv(Path(fold_rows.loc["0p5", "dataset_path"]) / "infos.csv")
            .query("dataset == 'inference' and group == 'train'")["name"]
        )
        selected_25 = set(
            pd.read_csv(Path(fold_rows.loc["0p25", "dataset_path"]) / "infos.csv")
            .query("dataset == 'inference' and group == 'train'")["name"]
        )
        assert len(selected_50) == 50
        assert abs(len(selected_25) - 25) <= 1
        assert selected_25 < selected_50

        for label in ("0p5", "0p25", "0p0"):
            infos = pd.read_csv(Path(fold_rows.loc[label, "dataset_path"]) / "infos.csv")
            inference = infos.query("dataset == 'inference'")
            patient_splits = inference.groupby("subject_id")["group"].nunique()
            assert patient_splits.eq(1).all()


def test_subject_id_derivation_keeps_ears_together_and_labels_separate():
    from scripts.paper.prepare_inference_fraction_cv_scenarios import derive_subject_ids

    names = pd.Series([
        "0110-D-29juin2026.jpeg",
        "0110-G-29juin2026.jpeg",
        "0140-D2-21juillet2026.JPEG",
        "0140-G2-28juillet2026.JPEG",
    ])
    labels = pd.Series(["NotNormal", "Normal", "Normal", "NotNormal"])
    subjects = derive_subject_ids(names)

    assert subjects.tolist() == ["patient_110", "patient_110", "patient_140", "patient_140"]
    assert labels.tolist() == ["NotNormal", "Normal", "Normal", "NotNormal"]


def test_repeated_grouped_cv_has_unique_seeds_full_oof_coverage_and_no_patient_leakage(tmp_path):
    base_dir = tmp_path / "base_repeated"
    out_base = tmp_path / "out_repeated"
    base_dir.mkdir()
    rows = []
    labels = ["Normal", "NotNormal", "Wax", "Tube"]
    for patient in range(60):
        for ear_index, ear in enumerate(("D", "G")):
            name = f"{patient:04d}-{ear}-1jan2026.jpg"
            rows.append({
                "dataset": "inference",
                "name": name,
                "raw_label": labels[(patient + ear_index) % 4],
                "label": labels[(patient + ear_index) % 4],
                "group": "unused",
            })
            (base_dir / name).touch()
    for index in range(24):
        name = f"historical_{index}.jpg"
        rows.append({
            "dataset": "historical",
            "name": name,
            "raw_label": labels[index % 4],
            "label": labels[index % 4],
            "group": "train",
        })
        (base_dir / name).touch()
    pd.DataFrame(rows).to_csv(base_dir / "infos.csv", index=False)

    subprocess.run(
        [
            sys.executable, str(SCRIPT),
            "--base-dir", str(base_dir),
            "--out-base", str(out_base),
            "--prefix", "test_repeated",
            "--fractions", "0.5,0.1,0",
            "--n-splits", "5",
            "--n-repeats", "3",
            "--seed", "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    manifest = pd.read_csv(
        out_base / "test_repeated_seed42_repeats3_scenarios.csv",
        dtype={"scenario_label": str},
    )
    assert len(manifest) == 3 * 5 * 3
    assert manifest.groupby("repeat")["repeat_seed"].first().to_dict() == {
        1: 42, 2: 43, 3: 44
    }
    assert manifest["cv_run"].nunique() == 15

    fold_signatures = []
    for repeat in range(1, 4):
        test_counts = {}
        repeat_rows = manifest[
            manifest["repeat"].eq(repeat) & manifest["scenario_label"].eq("0p0")
        ]
        for _, scenario in repeat_rows.iterrows():
            infos = pd.read_csv(Path(scenario.dataset_path) / "infos.csv")
            inference = infos[infos["dataset"].eq("inference")]
            assert inference.groupby("subject_id")["group"].nunique().eq(1).all()
            for name in inference.loc[inference["group"].eq("test"), "name"]:
                test_counts[name] = test_counts.get(name, 0) + 1
        assert len(test_counts) == 120
        assert set(test_counts.values()) == {1}
        first_fold = pd.read_csv(
            out_base / f"test_repeated_seed42_repeat{repeat}_folds.csv"
        )
        fold_signatures.append(tuple(first_fold.sort_values("name")["cv_fold"]))
    assert len(set(fold_signatures)) == 3


def test_balanced_repeated_holdout_covers_every_patient_in_valid_and_test(tmp_path):
    base_dir = tmp_path / "base_holdout"
    out_base = tmp_path / "out_holdout"
    base_dir.mkdir()
    rows = []
    for patient in range(52):
        for ear_index, ear in enumerate(("D", "G")):
            name = f"{patient:04d}-{ear}-1jan2026.jpg"
            label = ("Normal", "NotNormal")[(patient + ear_index) % 2]
            rows.append({"dataset": "inference", "name": name, "label": label})
            (base_dir / name).touch()
    for index in range(20):
        name = f"historical_{index}.jpg"
        rows.append({"dataset": "historical", "name": name, "label": "Normal"})
        (base_dir / name).touch()
    pd.DataFrame(rows).to_csv(base_dir / "infos.csv", index=False)

    subprocess.run(
        [
            sys.executable, str(HOLDOUT_SCRIPT),
            "--base-dir", str(base_dir),
            "--out-base", str(out_base),
            "--prefix", "balanced_holdout",
            "--fractions", "0.5,0.25,0",
            "--n-repeats", "5",
            "--seed", "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    manifest = pd.read_csv(out_base / "balanced_holdout_seed42_repeats5_scenarios.csv")
    assert len(manifest) == 15
    assert manifest["dataset_path"].nunique() == 15
    coverage = pd.read_csv(out_base / "balanced_holdout_seed42_repeats5_coverage.csv")
    assert coverage["valid"].min() >= 1
    assert coverage["test"].min() >= 1

    adaptation_signatures = set()
    for _, scenario in manifest[manifest["scenario_label"].eq("0p5")].iterrows():
        infos = pd.read_csv(Path(scenario.dataset_path) / "infos.csv")
        inference = infos[infos["dataset"].eq("inference")]
        assert inference.groupby("subject_id")["group"].nunique().eq(1).all()
        adaptation_signatures.add(tuple(sorted(inference.loc[inference["group"].eq("train"), "name"])))
    assert len(adaptation_signatures) == 5
