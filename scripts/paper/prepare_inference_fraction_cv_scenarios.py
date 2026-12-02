#!/usr/bin/env python3
"""Prepare inference fraction scenarios with CV or repeated 60/20/20 holdouts.

Historical samples are always assigned to training.  The inference samples are
    partitioned with StratifiedGroupKFold. In repeated-holdout mode
    (``--n-splits 1``), each repeat creates a fresh five-way partition, uses
    folds 1 and 2 as validation and test, and draws nested calibration subsets
    from the remaining three folds (60% of inference). Thus every fraction in
    a repeat has exactly the same validation and test rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from scripts.paper.prepare_inference_fraction_scenarios import ROOT


SUBJECT_FROM_FILENAME = re.compile(r"^(0*\d+)-[DG](?:\d+)?-", re.IGNORECASE)


def derive_subject_ids(names: pd.Series) -> pd.Series:
    """Derive the de-identified patient number while retaining ear-level rows."""
    subject_ids = names.astype(str).str.extract(SUBJECT_FROM_FILENAME, expand=False)
    missing = subject_ids.isna()
    if missing.any():
        examples = names[missing].astype(str).head(10).tolist()
        raise ValueError(
            "Could not derive a patient ID from every inference filename; "
            f"examples: {examples}. Add an explicit subject_id column instead."
        )
    return subject_ids.astype(int).astype(str).map(lambda value: f"patient_{value}")




def label_for(fraction: float) -> str:
    if fraction == 0:
        return "0p0"
    return f"{fraction:.3f}".rstrip("0").rstrip(".").replace(".", "p")


def allocation(labels: pd.Series, n_samples: int) -> dict[str, int]:
    counts = labels.astype(str).value_counts().sort_index().to_dict()
    total = sum(counts.values())
    if not 0 <= n_samples <= total:
        raise ValueError(f"Requested {n_samples} samples from a pool of {total}")
    if n_samples == 0:
        return {label: 0 for label in counts}

    quotas = {label: n_samples * count / total for label, count in counts.items()}
    selected = {label: int(np.floor(quota)) for label, quota in quotas.items()}
    remainder = n_samples - sum(selected.values())
    order = sorted(
        counts,
        key=lambda label: (quotas[label] - selected[label], counts[label], label),
        reverse=True,
    )
    for label in order[:remainder]:
        selected[label] += 1

    if n_samples >= len(counts):
        for label in counts:
            if selected[label] > 0:
                continue
            donors = [candidate for candidate in counts if selected[candidate] > 1]
            if not donors:
                raise ValueError("Cannot keep every class represented in calibration")
            donor = max(donors, key=lambda candidate: (selected[candidate], counts[candidate], candidate))
            selected[label] = 1
            selected[donor] -= 1
    return selected


def make_fold_assignments(
    inference: pd.DataFrame,
    n_splits: int,
    seed: int,
    group_column: str,
) -> pd.Series:
    if group_column not in inference.columns:
        raise ValueError(
            f"Group column {group_column!r} is absent; available columns: "
            f"{inference.columns.tolist()}"
        )
    if inference[group_column].isna().any():
        raise ValueError(f"Group column {group_column!r} contains missing values")

    labels = inference["label"].astype(str).to_numpy()
    raw_groups = inference[group_column].astype(str)
    # Randomize group ordering too: equal class-count groups can otherwise receive
    # identical SGKF assignments across seeds in some sklearn versions.
    order = np.random.default_rng(seed).permutation(sorted(raw_groups.unique()))
    mapping = {group:index for index,group in enumerate(order)}
    groups = raw_groups.map(mapping).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    assignments = np.zeros(len(inference), dtype=np.int64)
    dummy = np.zeros(len(inference), dtype=np.int8)
    for fold, (_, held_out) in enumerate(splitter.split(dummy, labels, groups), start=1):
        if np.any(assignments[held_out] != 0):
            raise AssertionError("An inference sample was assigned to multiple folds")
        assignments[held_out] = fold
    if np.any(assignments == 0):
        raise AssertionError("At least one inference sample was not assigned to a fold")

    check = pd.DataFrame({"group": groups, "fold": assignments}).groupby("group")["fold"].nunique()
    if (check != 1).any():
        raise AssertionError("A StratifiedGroupKFold group crosses fold boundaries")
    return pd.Series(assignments, index=inference.index, name="cv_fold")


def stratified_queues(pool: pd.DataFrame, seed: int) -> dict[str, list[int]]:
    rng = np.random.default_rng(seed)
    return {
        label: rng.permutation(
            pool.index[pool["label"].astype(str).eq(label)].to_numpy()
        ).astype(int).tolist()
        for label in sorted(pool["label"].astype(str).unique())
    }


def select_from_queues(pool: pd.DataFrame, queues: dict[str, list[int]], n_samples: int) -> set[int]:
    requested = allocation(pool["label"], n_samples)
    return {
        index
        for label, count in requested.items()
        for index in queues[label][:count]
    }


def nested_group_order(pool: pd.DataFrame, group_column: str, seed: int) -> list[str]:
    """Return one deterministic patient order shared by every support fraction."""
    groups = sorted(pool[group_column].astype(str).unique())
    ordered = np.random.default_rng(seed).permutation(groups).tolist()
    labels = {g:set(pool.loc[pool[group_column].astype(str).eq(g), 'label'].astype(str)) for g in groups}
    missing = set(pool['label'].astype(str))
    prefix = []
    while missing:
        best = max(ordered, key=lambda g: (len(labels[g] & missing), -int((pool[group_column].astype(str)==g).sum())))
        if not labels[best] & missing:
            raise ValueError('Cannot cover every support class')
        prefix.append(best); ordered.remove(best); missing -= labels[best]
    return prefix + ordered



def select_group_prefix(
    pool: pd.DataFrame,
    group_column: str,
    ordered_groups: list[str],
    target_images: int,
) -> set[int]:
    """Select the patient-prefix whose image count is closest to the target."""
    if target_images == 0:
        return set()
    sizes = pool.groupby(pool[group_column].astype(str)).size().to_dict()
    cumulative = np.cumsum([int(sizes[group]) for group in ordered_groups])
    classes = set(pool['label'].astype(str))
    covered = set()
    minimum = 0
    for group in ordered_groups:
        minimum += 1
        covered.update(pool.loc[pool[group_column].astype(str).eq(group), 'label'].astype(str))
        if covered == classes:
            break
    prefix_length = int(np.argmin(np.abs(cumulative[minimum-1:] - target_images))) + minimum
    selected_groups = set(ordered_groups[:prefix_length])
    return set(pool.index[pool[group_column].astype(str).isin(selected_groups)].astype(int))


def link_images(base: Path, target: Path, names: pd.Series, mode: str) -> None:
    for name in sorted(set(names.astype(str))):
        source = base / name
        destination = target / name
        if destination.exists() or destination.is_symlink():
            continue
        if not source.exists():
            raise FileNotFoundError(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if mode == "hardlink":
            os.link(source, destination)
        elif mode == "symlink":
            os.symlink(os.path.relpath(source, destination.parent), destination)
        else:
            shutil.copy2(source, destination)


def validate_manifest(
    rows: list[dict[str, object]],
    n_splits: int,
    n_repeats: int,
    fractions: list[float],
) -> None:
    manifest = pd.DataFrame(rows)
    folds_per_repeat = 1 if n_splits == 1 else n_splits
    expected = n_repeats * folds_per_repeat * len(fractions)
    if len(manifest) != expected:
        raise AssertionError(f"Expected {expected} scenarios, found {len(manifest)}")
    for repeat in range(1, n_repeats + 1):
        for fold in range(1, folds_per_repeat + 1):
            subset = manifest[
                manifest["repeat"].eq(repeat) & manifest["fold_in_repeat"].eq(fold)
            ]
            if subset["scenario_fraction"].tolist() != fractions:
                raise AssertionError(f"Unexpected fraction order for repeat {repeat}, fold {fold}")
            if subset["valid_fold"].nunique() != 1 or int(subset["valid_fold"].iloc[0]) != fold:
                raise AssertionError(f"Unexpected validation fold for repeat {repeat}, fold {fold}")
            expected_test = 2 if n_splits == 1 else fold % n_splits + 1
            if subset["test_fold"].nunique() != 1 or int(subset["test_fold"].iloc[0]) != expected_test:
                raise AssertionError(f"Unexpected test fold for repeat {repeat}, fold {fold}")

DEFAULT_FRACTIONS = "0.5,0.25,0.1,0.05,0.02,0"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = ROOT / "data/otite_ds_64/USA_Turquie_Chili_GMFUNL_inference"
DEFAULT_OUT = ROOT / "data/otite_ds_64"

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--out-base", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--prefix", default="USA_Turquie_Chili_GMFUNL_inference_fraction_v2")
    parser.add_argument("--fractions", default=DEFAULT_FRACTIONS)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-column",
        default="subject_id",
        help=(
            "Patient/entity ID kept intact by StratifiedGroupKFold. When subject_id "
            "is absent it is derived from filenames such as 0110-D-... and 0110-G-...."
        ),
    )
    parser.add_argument("--image-mode", choices=("hardlink", "symlink", "copy"), default="hardlink")
    args = parser.parse_args()

    fractions = [float(value) for value in args.fractions.split(",") if value.strip()]
    if fractions != sorted(fractions, reverse=True):
        raise ValueError("Fractions must be supplied in descending order for nested calibration sets")
    if fractions[-1] != 0.0:
        raise ValueError("The final fraction must be 0 (the historical-only baseline)")

    infos_path = args.base_dir / "infos.csv"
    base = pd.read_csv(infos_path)
    # Remove exact metadata duplicates; conflicting labels/domains fail closed.
    if base.groupby('name')[['label','dataset']].nunique().gt(1).any().any():
        raise ValueError('Same image name has conflicting labels or domains')
    base = base.drop_duplicates('name').reset_index(drop=True)
    if args.group_column != 'subject_id':
        raise ValueError('Corrected experiments require --group-column subject_id')
    required = {"dataset", "name", "label"}
    missing = required.difference(base.columns)
    if missing:
        raise ValueError(f"Missing required infos.csv columns: {sorted(missing)}")
    inference = base[base["dataset"].eq("inference")].copy()
    historical = base[~base["dataset"].eq("inference")].copy()
    if inference.empty or historical.empty:
        raise ValueError("Both inference and historical rows are required")
    if args.group_column == "subject_id" and "subject_id" not in inference.columns:
        base["subject_id"] = pd.NA
        base.loc[inference.index, "subject_id"] = derive_subject_ids(inference["name"])
        inference = base.loc[inference.index].copy()
        historical = base.loc[historical.index].copy()

    args.out_base.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    fold_manifest_paths: list[Path] = []
    total_inference = len(inference)
    folds_per_repeat = 1 if args.n_splits == 1 else args.n_splits
    partition_splits = 5 if args.n_splits == 1 else args.n_splits
    for repeat in range(1, args.n_repeats + 1):
        repeat_seed = args.seed + repeat - 1
        repeated = inference.copy()
        repeated["cv_fold"] = make_fold_assignments(
            repeated,
            n_splits=partition_splits,
            seed=repeat_seed,
            group_column=args.group_column,
        )
        fold_manifest_path = args.out_base / (
            f"{args.prefix}_seed{args.seed}_repeat{repeat}_folds.csv"
        )
        fold_manifest = repeated[["name", "label", args.group_column]].copy()
        if args.group_column == "name":
            fold_manifest = fold_manifest.loc[:, ~fold_manifest.columns.duplicated()]
        fold_manifest["cv_fold"] = repeated["cv_fold"].to_numpy()
        fold_manifest["repeat"] = repeat
        fold_manifest["repeat_seed"] = repeat_seed
        fold_manifest.to_csv(fold_manifest_path, index=False)
        fold_manifest_paths.append(fold_manifest_path)
        fold_sha = hashlib.sha256(fold_manifest_path.read_bytes()).hexdigest()

        for fold in range(1, folds_per_repeat + 1):
            cv_run = (repeat - 1) * folds_per_repeat + fold
            valid_fold = fold
            test_fold = 2 if args.n_splits == 1 else fold % args.n_splits + 1
            valid_idx = set(repeated.index[repeated["cv_fold"].eq(valid_fold)].astype(int))
            test_idx = set(repeated.index[repeated["cv_fold"].eq(test_fold)].astype(int))
            candidate = repeated[~repeated["cv_fold"].isin([valid_fold, test_fold])]
            group_order = nested_group_order(
                candidate, args.group_column, repeat_seed + fold * 10_000
            )
            previous_selection: set[int] | None = None

            for fraction in fractions:
                target_calibration = int(round(total_inference * fraction))
                selected = select_group_prefix(
                    candidate, args.group_column, group_order, target_calibration
                )
                if previous_selection is not None and not selected.issubset(previous_selection):
                    raise AssertionError(
                        f"Calibration sets are not nested for repeat {repeat}, fold {fold}, "
                        f"fraction {fraction}"
                    )
                previous_selection = selected
                if selected & valid_idx or selected & test_idx or valid_idx & test_idx:
                    raise AssertionError("Calibration, validation, and test overlap")

                scenario_label = label_for(fraction)
                output_dir = args.out_base / (
                    f"{args.prefix}_r{repeat}_cv{fold}_train{scenario_label}_seed{repeat_seed}"
                )
                if output_dir.exists() and any(output_dir.iterdir()):
                    raise FileExistsError(f"Refusing to overwrite existing scenario {output_dir}")
                output_dir.mkdir(parents=True, exist_ok=True)

                output = base.copy()
                output["group"] = "unused"
                output.loc[historical.index, "group"] = "train"
                output.loc[list(selected), "group"] = "train"
                output.loc[list(valid_idx), "group"] = "valid"
                output.loc[list(test_idx), "group"] = "test"
                output.to_csv(output_dir / "infos.csv", index=False)
                link_images(args.base_dir, output_dir, output["name"], args.image_mode)

                inference_groups = output.loc[inference.index, "group"]
                summary = {
                "evaluation_protocol": "patient_inductive_v2",
                "support_selection": "class_covered_patient_prefix",
                "repeat": repeat,
                "repeat_seed": repeat_seed,
                "fold_in_repeat": fold,
                "cv_run": cv_run,
                "valid_fold": valid_fold,
                "test_fold": test_fold,
                "scenario_fraction": fraction,
                "scenario_label": scenario_label,
                "seed": repeat_seed,
                "group_column": args.group_column,
                "dataset_path": str(output_dir),
                "total_inference": total_inference,
                "target_inference_train": target_calibration,
                "inference_train": int(inference_groups.eq("train").sum()),
                "inference_valid": int(inference_groups.eq("valid").sum()),
                "inference_test": int(inference_groups.eq("test").sum()),
                "inference_unused": int(inference_groups.eq("unused").sum()),
                "inference_train_subjects": int(
                    output.loc[inference.index[inference_groups.eq("train")], args.group_column].nunique()
                ),
                "inference_valid_subjects": int(
                    output.loc[inference.index[inference_groups.eq("valid")], args.group_column].nunique()
                ),
                "inference_test_subjects": int(
                    output.loc[inference.index[inference_groups.eq("test")], args.group_column].nunique()
                ),
                "historical_train": int(output.loc[historical.index, "group"].eq("train").sum()),
                "fold_manifest_sha256": fold_sha,
                "split_manifest_sha256": fold_sha,
                "infos_sha256": hashlib.sha256((output_dir / "infos.csv").read_bytes()).hexdigest(),
                }
                (output_dir / "scenario_summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n"
                )
                rows.append(summary)

    validate_manifest(rows, args.n_splits, args.n_repeats, fractions)
    suffix = f"_repeats{args.n_repeats}" if args.n_repeats > 1 else ""
    scenario_manifest = args.out_base / f"{args.prefix}_seed{args.seed}{suffix}_scenarios.csv"
    pd.DataFrame(rows).to_csv(scenario_manifest, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Wrote {len(fold_manifest_paths)} fold manifests")
    print(f"Wrote {len(rows)} scenarios: {scenario_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
