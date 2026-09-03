#!/usr/bin/env python3
"""Prepare patient-grouped 60/20/20 repeated target-domain holdouts.

Each repeat creates an independently seeded five-way StratifiedGroupKFold
partition of the inference patients. One fold is validation, one fold is test,
and the remaining three folds form the adaptation/training candidate pool.

Thus --n-repeats 5 creates exactly five independent 60/20/20 holdouts total,
not 5 x 5 rotating CV runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from scripts.paper.prepare_inference_fraction_cv_scenarios import (
    DEFAULT_BASE,
    DEFAULT_OUT,
    derive_subject_ids,
    label_for,
    link_images,
    make_fold_assignments,
    nested_group_order,
    select_group_prefix,
)


def repeated_holdout_assignments(
    inference: pd.DataFrame,
    *,
    n_repeats: int,
    n_splits: int,
    seed: int,
    group_column: str,
) -> list[pd.DataFrame]:
    """Return independently seeded patient-grouped 60/20/20 holdouts."""
    if n_splits != 5:
        raise ValueError(
            "This repeated-holdout design requires --n-splits 5 "
            "to obtain approximately 60/20/20 train-pool/valid/test splits."
        )
    if n_repeats < 1:
        raise ValueError("--n-repeats must be at least 1")

    repeats: list[pd.DataFrame] = []
    split_signatures: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

    for repeat in range(1, n_repeats + 1):
        current = inference.copy()
        repeat_seed = seed + repeat - 1

        # A fresh patient-grouped five-way partition for every repeat.
        current["holdout_fold"] = make_fold_assignments(
            current,
            n_splits=n_splits,
            seed=repeat_seed,
            group_column=group_column,
        ).to_numpy()

        # One 20% fold for validation, one 20% fold for test,
        # and the remaining three folds (~60%) for adaptation/training support.
        valid_fold = 1
        test_fold = 2
        current["role"] = "adapt_pool"
        current.loc[current["holdout_fold"].eq(valid_fold), "role"] = "valid"
        current.loc[current["holdout_fold"].eq(test_fold), "role"] = "test"

        valid_subjects = tuple(sorted(
            current.loc[current["role"].eq("valid"), group_column].astype(str).unique()
        ))
        test_subjects = tuple(sorted(
            current.loc[current["role"].eq("test"), group_column].astype(str).unique()
        ))
        signature = (valid_subjects, test_subjects)
        if signature in split_signatures:
            raise AssertionError(
                "A repeated holdout produced the same validation/test patient split "
                "as an earlier repeat. Change the base seed."
            )
        split_signatures.add(signature)

        current["repeat"] = repeat
        current["repeat_seed"] = repeat_seed
        current["partition_seed"] = repeat_seed
        current["valid_fold"] = valid_fold
        current["test_fold"] = test_fold
        repeats.append(current)

    return repeats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--out-base", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--prefix", default="USA_Turquie_Chili_GMFUNL_patient_r5holdout")
    parser.add_argument("--fractions", default="0.5,0.25,0.1,0.02,0")
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-column", default="subject_id")
    parser.add_argument("--image-mode", choices=("hardlink", "symlink", "copy"), default="hardlink")
    args = parser.parse_args()

    fractions = [float(value) for value in args.fractions.split(",") if value.strip()]
    if fractions != sorted(fractions, reverse=True) or fractions[0] != 0.5 or fractions[-1] != 0:
        raise ValueError("Fractions must descend from 0.5 to 0")
    base = pd.read_csv(args.base_dir / "infos.csv")
    required = {"dataset", "name", "label"}
    missing = required.difference(base.columns)
    if missing:
        raise ValueError(f"Missing infos.csv columns: {sorted(missing)}")
    inference = base[base["dataset"].eq("inference")].copy()
    historical = base[~base["dataset"].eq("inference")].copy()
    if args.group_column == "subject_id" and "subject_id" not in inference:
        base["subject_id"] = pd.NA
        base.loc[inference.index, "subject_id"] = derive_subject_ids(inference["name"])
        inference = base.loc[inference.index].copy()
        historical = base.loc[historical.index].copy()
    args.out_base.mkdir(parents=True, exist_ok=True)
    total = len(inference)
    rows = []
    repeated_assignments = repeated_holdout_assignments(
        inference,
        n_repeats=args.n_repeats,
        n_splits=args.n_splits,
        seed=args.seed,
        group_column=args.group_column,
    )

    for repeated in repeated_assignments:
        repeat = int(repeated["repeat"].iloc[0])
        repeat_seed = args.seed + repeat - 1
        valid_fold = int(repeated["valid_fold"].iloc[0])
        test_fold = int(repeated["test_fold"].iloc[0])
        partition_seed = int(repeated["partition_seed"].iloc[0])
        valid_idx = set(repeated.index[repeated["role"].eq("valid")].astype(int))
        test_idx = set(repeated.index[repeated["role"].eq("test")].astype(int))
        candidate = repeated[repeated["role"].eq("adapt_pool")]
        order = nested_group_order(candidate, args.group_column, repeat_seed + 10_000)
        split_manifest = repeated[[
            "name", "label", args.group_column, "holdout_fold", "role",
            "repeat", "repeat_seed", "partition_seed", "valid_fold", "test_fold",
        ]].copy()
        split_path = args.out_base / f"{args.prefix}_seed{args.seed}_repeat{repeat}_split.csv"
        split_manifest.to_csv(split_path, index=False)
        split_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
        previous = None

        for fraction in fractions:
            target = int(round(total * fraction))
            selected = select_group_prefix(candidate, args.group_column, order, target)
            if previous is not None and not selected.issubset(previous):
                raise AssertionError("Adaptation supports are not nested")
            previous = selected
            if selected & valid_idx or selected & test_idx or valid_idx & test_idx:
                raise AssertionError("Patient-group split overlap")
            scenario_label = label_for(fraction)
            output_dir = args.out_base / (
                f"{args.prefix}_r{repeat}_holdout1_train{scenario_label}_seed{repeat_seed}"
            )
            if output_dir.exists() and any(output_dir.iterdir()):
                raise FileExistsError(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output = base.copy()
            output["group"] = "unused"
            output.loc[historical.index, "group"] = "train"
            output.loc[list(selected), "group"] = "train"
            output.loc[list(valid_idx), "group"] = "valid"
            output.loc[list(test_idx), "group"] = "test"
            output.to_csv(output_dir / "infos.csv", index=False)
            link_images(args.base_dir, output_dir, output["name"], args.image_mode)
            groups = output.loc[inference.index, "group"]
            summary = {
                "split_design": "repeated_holdout",
                "repeat": repeat,
                "repeat_seed": repeat_seed,
                "fold_in_repeat": 1,
                "cv_run": repeat,
                "valid_fold": valid_fold,
                "test_fold": test_fold,
                "partition_seed": partition_seed,
                "scenario_fraction": fraction,
                "scenario_label": scenario_label,
                "seed": repeat_seed,
                "group_column": args.group_column,
                "dataset_path": str(output_dir),
                "total_inference": total,
                "target_inference_train": target,
                "inference_train": int(groups.eq("train").sum()),
                "inference_valid": int(groups.eq("valid").sum()),
                "inference_test": int(groups.eq("test").sum()),
                "inference_unused": int(groups.eq("unused").sum()),
                "inference_train_subjects": int(output.loc[inference.index[groups.eq("train")], args.group_column].nunique()),
                "inference_valid_subjects": int(output.loc[inference.index[groups.eq("valid")], args.group_column].nunique()),
                "inference_test_subjects": int(output.loc[inference.index[groups.eq("test")], args.group_column].nunique()),
                "historical_train": int(len(historical)),
                "split_manifest_sha256": split_sha,
                "infos_sha256": hashlib.sha256((output_dir / "infos.csv").read_bytes()).hexdigest(),
            }
            (output_dir / "scenario_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            rows.append(summary)

    manifest = pd.DataFrame(rows)
    if len(manifest) != args.n_repeats * len(fractions):
        raise AssertionError("Unexpected scenario count")
    path = args.out_base / f"{args.prefix}_seed{args.seed}_repeats{args.n_repeats}_scenarios.csv"
    manifest.to_csv(path, index=False)
    coverage = pd.concat(
        [frame[["name", "label", args.group_column, "repeat", "role"]] for frame in repeated_assignments],
        ignore_index=True,
    )
    coverage_table = (
        coverage.groupby(["name", "label", args.group_column, "role"])
        .size().unstack(fill_value=0).reset_index()
    )
    for role in ("adapt_pool", "valid", "test"):
        if role not in coverage_table:
            coverage_table[role] = 0
    coverage_path = args.out_base / f"{args.prefix}_seed{args.seed}_repeats{args.n_repeats}_coverage.csv"
    coverage_table.to_csv(coverage_path, index=False)
    print(manifest.to_string(index=False))
    print(f"Wrote {len(manifest)} scenarios: {path}")
    print(f"Wrote balanced role coverage: {coverage_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
