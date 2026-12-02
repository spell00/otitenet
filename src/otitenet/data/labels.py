"""Canonical label mapping for otoscopy datasets."""

from __future__ import annotations


FOUR_CLASS_LABEL_MAP = {
    # Normal
    "Normal": "Normal",
    "normal": "Normal",
    "NotNormal": "NotNormal",
    "notNormal": "NotNormal",
    # Abnormal finding / needs attention
    "Effusion": "NotNormal",
    "Aom": "NotNormal",
    "AOM": "NotNormal",
    "CSOM": "NotNormal",
    "Anormal": "NotNormal",
    "anormal": "NotNormal",
    "Ano": "NotNormal",
    "Chronic": "NotNormal",
    "Chornic": "NotNormal",
    "Chronic otitis media": "NotNormal",
    "OtitExterna": "NotNormal",
    "OtitisEksterna": "NotNormal",
    "Pseudomebrane": "NotNormal",
    "PseduoMembran": "NotNormal",
    "tympanoskleros": "NotNormal",
    "Myringosclerosis": "NotNormal",
    "myringosclerosis": "NotNormal",
    "foreign": "NotNormal",
    "Foreign": "NotNormal",
    # Wax
    "earwax": "Wax",
    "Earwax": "Wax",
    "Wax": "Wax",
    "earwax plug": "Wax",
    "Earwax plug": "Wax",
    # Tube
    "Tube": "Tube",
    "Earventulation": "Tube",
}


LABEL_SCHEMES = {
    "binary": {
        "label": "Binary: Normal / NotNormal",
        "labels": ("Normal", "NotNormal"),
    },
    "four_class": {
        "label": "Four class: Normal / NotNormal / Wax / Tube",
        "labels": ("Normal", "NotNormal", "Wax", "Tube"),
    },
    "three_class": {
        "label": "Three class softmax: Normal / NotNormal / Wax (tube-only is Normal)",
        "labels": ("Normal", "NotNormal", "Wax"),
    },
    "five_class": {
        "label": "Five class softmax: Normal / Otitis / Perforation / Other / Wax (tube-only is Normal)",
        "labels": ("Normal", "Otitis", "Perforation", "Other", "Wax"),
    },
}

DEFAULT_LABEL_SCHEME = "four_class"
CANONICAL_LABELS = LABEL_SCHEMES[DEFAULT_LABEL_SCHEME]["labels"]
TASK_LABEL_SCHEMES = {
    "notNormal": "binary",
    "otite_four_class": "four_class",
    "otitis_four_class": "four_class",
    "otitis_four_class_071426": "four_class",
    "four_classes_220726": "four_class",
    "otitenet_softmax3_perforation20261102": "three_class",
    "otitenet_softmax5_perforation20261102": "five_class",
    "otitenet_crop_4classes_20261102": "four_class",
    "otitenet_crop_4classes_curated_20261103": "four_class",
    "otitenet_crop_binary_benignwax_tube_20261103": "binary",
    "otitenet_v2_hpo_cv10_binary_20261103": "binary",
    "otitenet_v2_hpo_cv10_four_classes_20261103": "four_class",
    "otitenet_v2_hpo_cv10_binary_stratified_20261103": "binary",
    "otitenet_v2_hpo_cv10_four_classes_stratified_20261103": "four_class",
    "otitenet_clean_cv4x5_20261102_binary": "binary",
    "otitenet_clean_cv4x5_20261102_three": "three_class",
    "otitenet_clean_cv4x5_20261102_five": "five_class",
}
DEFAULT_LABEL_TASK = "notNormal"


def normalize_label(label: object, *, scheme: str = DEFAULT_LABEL_SCHEME, strict: bool = True) -> str:
    """Map a raw dataset label to the canonical training label."""
    if scheme not in LABEL_SCHEMES:
        raise ValueError(f"Unknown label scheme {scheme!r}. Expected one of: {', '.join(LABEL_SCHEMES)}")

    raw = str(label).strip()
    if scheme in {"three_class", "five_class"}:
        if raw in LABEL_SCHEMES[scheme]["labels"]:
            return raw
        if strict:
            raise ValueError(f"Unknown pre-encoded label {raw!r} for {scheme}")
        return raw
    if raw in FOUR_CLASS_LABEL_MAP:
        mapped = FOUR_CLASS_LABEL_MAP[raw]
        if scheme == "binary" and mapped != "Normal":
            return "NotNormal"
        return mapped
    if strict:
        known = ", ".join(sorted(FOUR_CLASS_LABEL_MAP))
        raise ValueError(f"Unknown otoscopy label {raw!r}. Add it to LABEL_MAP. Known labels: {known}")
    return raw


def label_scheme_labels(scheme: str) -> tuple[str, ...]:
    if scheme not in LABEL_SCHEMES:
        raise ValueError(f"Unknown label scheme {scheme!r}. Expected one of: {', '.join(LABEL_SCHEMES)}")
    return LABEL_SCHEMES[scheme]["labels"]


def label_scheme_display_name(scheme: str) -> str:
    if scheme not in LABEL_SCHEMES:
        return str(scheme)
    return LABEL_SCHEMES[scheme]["label"]


def label_scheme_for_task(task: object) -> str:
    text = str(task or DEFAULT_LABEL_TASK)
    if text.startswith("SMOKE_TEST_"):
        return "binary"
    if (
        text == "patient_inductive_v3_cv4x5_4classes" or text == "patient_inductive_v3_rotating5fold_4classes" or text.startswith("four_classes")
        or text.startswith("otite_four_class")
        or text.startswith("otitis_four_class")
    ):
        return "four_class"
    return TASK_LABEL_SCHEMES.get(text, "binary")


def task_display_name(task: object) -> str:
    text = str(task or DEFAULT_LABEL_TASK)
    if text == "notNormal":
        return "Binary: Normal / NotNormal"
    if (
        text.startswith("otite_four_class")
        or text.startswith("otitis_four_class")
        or text == "patient_inductive_v3_cv4x5_4classes" or text == "patient_inductive_v3_rotating5fold_4classes" or text.startswith("four_classes")
    ):
        return "Four class: Normal / NotNormal / Wax / Tube"
    return text


def labels_for_task(task: object) -> tuple[str, ...]:
    return label_scheme_labels(label_scheme_for_task(task))


def label_summary_for_task(task: object) -> str:
    labels = labels_for_task(task)
    return f"{len(labels)} classes: {', '.join(labels)}"
