"""
Model loading and caching utilities.

Handles loading trained models, prototypes, and associated metadata
with proper caching and fallback logic.
"""

import os
import json
import pickle
import random

import torch
import numpy as np
import streamlit as st

from otitenet.data.data_getters import GetData
from otitenet.models.cnn import Net, Net_shap
from otitenet.app.utils import get_model_params_path


def _safe_positive_int(value, default: int = 1) -> int:
    text = str(value or "").strip()

    if text == "" or text.lower() in {"none", "nan", "null"}:
        return int(default)

    try:
        parsed = int(float(text))
    except Exception:
        return int(default)

    return parsed if parsed > 0 else int(default)


def _sanitize_path_param(value: str, default: str) -> str:
    """Sanitize a path parameter, returning default if value is NaN/empty/invalid."""
    if value is None:
        return default

    text = str(value).strip()

    if not text or text.lower() in {"none", "nan", "null"}:
        return default

    return text


def _find_model_file(directory: str) -> str:
    """
    Resolve a model checkpoint inside a directory.

    Every location supporting model.pth also supports best_model.pth.

    Priority:
        1. model.pth
        2. best_model.pth

    If neither exists, return the expected model.pth path so downstream
    errors remain informative.
    """
    model_path = os.path.join(directory, "model.pth")
    best_model_path = os.path.join(directory, "best_model.pth")

    if os.path.exists(model_path):
        return model_path

    if os.path.exists(best_model_path):
        return best_model_path

    return model_path


def _cnn_mlp_variant_from_artifact(model_path: str, state_dict=None) -> str:
    """Infer the supervised comparison variant from provenance or checkpoint keys."""
    path_parts = str(model_path or "").replace("\\", "/").lower().split("/")
    for part in reversed(path_parts[:-1]):
        if part in {"cnn_transfer", "cnn_scratch", "mlp"}:
            return part

    keys = set(state_dict) if isinstance(state_dict, dict) else set()
    if any(key.startswith("feature_net.") for key in keys):
        return "mlp"
    if any(key.startswith("head.") for key in keys):
        return "cnn_scratch"
    return "cnn_transfer"


def _build_cnn_mlp_checkpoint_model(
    variant: str,
    model_name: str,
    n_classes: int,
    new_size: int,
):
    """Recreate the exact model class used to write a CNN/MLP checkpoint."""
    from otitenet.train.train_cnn_mlp_compare import ImageMLP, SimpleCNN, TransferNet

    if variant == "mlp":
        return ImageMLP((3, int(new_size), int(new_size)), int(n_classes))
    if variant == "cnn_scratch":
        return SimpleCNN(int(n_classes))
    if variant == "cnn_transfer":
        return TransferNet(str(model_name), int(n_classes), transfer_learning=False)
    raise ValueError(f"Unsupported CNN/MLP checkpoint variant: {variant}")


@st.cache_resource
def resolve_model_paths(
    base_dir: str,
    normalize_val: str,
    dist_fct_val: str,
    requested_k: int,
):
    """
    Find model/prototype paths, falling back across dist_fct and knn folders.

    Supports both:
        model.pth
        best_model.pth

    Args:
        base_dir: Base directory containing model files
        normalize_val: Normalization setting ('yes'/'no')
        dist_fct_val: Distance function ('euclidean'/'cosine')
        requested_k: Requested number of neighbors

    Returns:
        Tuple of (model_path, prototype_path, resolved_k)
    """
    normalize_val = _sanitize_path_param(normalize_val, "no")
    dist_fct_val = _sanitize_path_param(dist_fct_val, "euclidean")

    norm_base_dir = os.path.join(base_dir, f"norm{normalize_val}")

    all_candidates = []

    # Remove duplicates while preserving priority.
    dist_fct_options = list(
        dict.fromkeys(
            [
                dist_fct_val,
                "euclidean",
                "cosine",
                "none",
            ]
        )
    )

    for dist_fct in dist_fct_options:
        norm_dir = os.path.join(norm_base_dir, f"dist_{dist_fct}")

        if not os.path.exists(norm_dir):
            continue

        # First try the exact requested k.
        requested_dir = os.path.join(norm_dir, f"knn{requested_k}")

        model_path = _find_model_file(requested_dir)
        proto_path = os.path.join(requested_dir, "prototypes.pkl")

        if os.path.exists(model_path) and os.path.exists(proto_path):
            return model_path, proto_path, requested_k

        # Otherwise search every available k folder.
        try:
            for entry in os.listdir(norm_dir):
                if not entry.startswith("knn"):
                    continue

                k_str = entry[3:]

                try:
                    k_val = int(k_str)
                except ValueError:
                    continue

                cand_dir = os.path.join(norm_dir, entry)

                cand_model = _find_model_file(cand_dir)
                cand_proto = os.path.join(cand_dir, "prototypes.pkl")

                if os.path.exists(cand_model) and os.path.exists(cand_proto):
                    diff = abs(k_val - requested_k)

                    all_candidates.append(
                        (
                            diff,
                            k_val,
                            cand_model,
                            cand_proto,
                        )
                    )

        except Exception:
            continue

    # Choose the closest available k.
    if all_candidates:
        all_candidates.sort(key=lambda x: (x[0], x[1]))

        _, best_k, best_model, best_proto = all_candidates[0]

        return best_model, best_proto, best_k

    # Fallback paths for informative downstream FileNotFoundError.
    norm_dir = os.path.join(
        norm_base_dir,
        f"dist_{dist_fct_val}",
    )

    requested_dir = os.path.join(
        norm_dir,
        f"knn{requested_k}",
    )

    model_path = _find_model_file(requested_dir)
    proto_path = os.path.join(requested_dir, "prototypes.pkl")

    return model_path, proto_path, requested_k


def load_saved_search_params(model_log_dir: str) -> dict:
    """
    Load hyperparameter search params from params.json if available.

    Args:
        model_log_dir: Directory containing params.json

    Returns:
        Dictionary of search parameters, or empty dict if unavailable.
    """
    params_path = os.path.join(model_log_dir, "params.json")

    if not os.path.exists(params_path):
        return {}

    try:
        with open(params_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        search_params = payload.get("search_params") or {}

        if isinstance(search_params, dict):
            return search_params

    except Exception:
        return {}

    return {}


def load_model_parameters(model_dir: str) -> dict:
    """
    Load complete model parameters from parameters.json saved during training.

    This includes optimized and fixed hyperparameters.

    Args:
        model_dir: Directory containing model and parameters.json

    Returns:
        Dictionary with all parameters, or empty dict if unavailable.
    """
    params_path = os.path.join(model_dir, "parameters.json")

    if not os.path.exists(params_path):
        print(f"⚠️  No parameters.json found at {params_path}")
        return {}

    try:
        with open(params_path, "r", encoding="utf-8") as f:
            params = json.load(f)

        print(f"✅ Loaded parameters from {params_path}")

        return params

    except Exception as e:
        print(f"❌ Error loading parameters from {params_path}: {e}")
        return {}


@st.cache_resource
def _load_model_and_prototypes_cached(
    model_name,
    task,
    new_size,
    fgsm,
    n_calibration,
    classif_loss,
    dloss,
    prototypes_to_use,
    n_positives,
    n_negatives,
    n_neighbors,
    normalize,
    dist_fct,
    device,
    path,
    valid_dataset,
    train_datasets="",
    test_dataset="",
    split_config_in_path=False,
    log_path="",
    base_resize_size=64,
):
    """
    Cached internal loader for the model, SHAP model, prototypes and dataset.

    Every candidate directory accepts either:
        model.pth
        best_model.pth
    """
    import argparse

    _args = argparse.Namespace(
        model_name=model_name,
        task=task,
        new_size=int(new_size),
        base_resize_size=int(base_resize_size),
        fgsm=str(fgsm),
        n_calibration=str(n_calibration),
        classif_loss=str(classif_loss),
        dloss=str(dloss),
        prototypes_to_use=str(prototypes_to_use),
        n_positives=str(n_positives),
        n_negatives=str(n_negatives),
        n_neighbors=int(n_neighbors),
        normalize=str(normalize),
        dist_fct=str(dist_fct),
        device=str(device),
        path=str(path),
        valid_dataset=str(valid_dataset),
        train_datasets=str(train_datasets or ""),
        test_dataset=str(test_dataset or ""),
        split_config_in_path=bool(split_config_in_path),
        _split_config_in_path=bool(split_config_in_path),
    )

    # Reproducible split/setup.
    random.seed(1)
    torch.manual_seed(1)
    np.random.seed(1)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1)

    def _valid_path_text(value) -> str:
        try:
            if value is None:
                return ""

            arr = np.asarray(value)

            if arr.shape == () and bool(np.isnan(value)):
                return ""

        except Exception:
            pass

        text = str(value or "").strip()

        if text.lower() in {
            "",
            "none",
            "nan",
            "null",
            "<na>",
            "—",
        }:
            return ""

        return text

    candidates = []

    # ---------------------------------------------------------
    # 1. Explicit log_path
    # ---------------------------------------------------------
    direct_dir = _valid_path_text(log_path)

    if direct_dir:
        candidates.append(
            (
                _find_model_file(direct_dir),
                os.path.join(direct_dir, "prototypes.pkl"),
                int(_args.n_neighbors),
            )
        )

    # ---------------------------------------------------------
    # 2. Current canonical best_models path
    # ---------------------------------------------------------
    params = get_model_params_path(_args)

    parts = params.split("/")

    base_params = "/".join(parts[:-3])

    base_dir = (
        f"logs/best_models/"
        f"{_args.task}/"
        f"{_args.model_name}/"
        f"{base_params}"
    )

    candidates.append(
        resolve_model_paths(
            base_dir,
            _args.normalize,
            _args.dist_fct,
            int(_args.n_neighbors),
        )
    )

    # ---------------------------------------------------------
    # 3. Legacy path without split_config component
    # ---------------------------------------------------------
    if bool(split_config_in_path):
        _args.split_config_in_path = False
        _args._split_config_in_path = False

        legacy_params = get_model_params_path(_args)

        legacy_parts = legacy_params.split("/")

        legacy_base_params = "/".join(legacy_parts[:-3])

        legacy_base_dir = (
            f"logs/best_models/"
            f"{_args.task}/"
            f"{_args.model_name}/"
            f"{legacy_base_params}"
        )

        candidates.append(
            resolve_model_paths(
                legacy_base_dir,
                _args.normalize,
                _args.dist_fct,
                int(_args.n_neighbors),
            )
        )

    # CNN/MLP comparison checkpoints are supervised feature extractors and do
    # not persist Siamese ``prototypes.pkl`` files.  Their learned heads are
    # fitted from freshly encoded training embeddings, so only the checkpoint
    # is required here.
    direct_is_cnn_mlp = bool(
        direct_dir
        and "cnn_mlp_compare" in direct_dir.replace("\\", "/").split("/")
    )

    # ---------------------------------------------------------
    # Find first complete candidate.
    # ---------------------------------------------------------
    model_path, proto_path, resolved_k = candidates[0]

    for (
        candidate_model_path,
        candidate_proto_path,
        candidate_k,
    ) in candidates:
        candidate_is_direct_cnn_mlp = bool(
            direct_is_cnn_mlp
            and candidate_model_path == candidates[0][0]
        )
        if os.path.exists(candidate_model_path) and (
            os.path.exists(candidate_proto_path) or candidate_is_direct_cnn_mlp
        ):
            model_path = candidate_model_path
            proto_path = candidate_proto_path
            resolved_k = candidate_k
            break

    # ---------------------------------------------------------
    # Fail with useful diagnostics.
    # ---------------------------------------------------------
    selected_is_cnn_mlp = bool(
        direct_is_cnn_mlp and model_path == candidates[0][0]
    )
    if not os.path.exists(model_path) or (
        not selected_is_cnn_mlp and not os.path.exists(proto_path)
    ):
        checked = []

        for candidate_model_path, candidate_proto_path, candidate_k in candidates:
            candidate_dir = os.path.dirname(candidate_model_path)

            checked.append(
                (
                    f"[k={candidate_k}] "
                    f"{os.path.join(candidate_dir, 'model.pth')} OR "
                    f"{os.path.join(candidate_dir, 'best_model.pth')} "
                    f"+ {candidate_proto_path}"
                )
            )

        raise FileNotFoundError(
            "Model/prototype files not found. Checked:\n"
            + "\n".join(checked)
        )

    model_dir = os.path.dirname(model_path)

    # ---------------------------------------------------------
    # Dataset setup
    # ---------------------------------------------------------
    data_getter = GetData(
        _args.path,
        _args.valid_dataset,
        _args,
        manifest_dir=None,  # Inference must not overwrite saved training split manifests.
    )

    data, unique_labels, unique_batches = data_getter.get_variables()

    n_cats = len(unique_labels)
    n_batches = len(unique_batches)

    # Keep args synchronized with fallback-selected K.
    try:
        _args.n_neighbors = resolved_k
    except Exception:
        pass

    # ---------------------------------------------------------
    # Load model
    # ---------------------------------------------------------
    cnn_mlp_variant = (
        _cnn_mlp_variant_from_artifact(model_path)
        if selected_is_cnn_mlp
        else None
    )
    try:
        model_state = torch.load(
            model_path,
            map_location=_args.device,
        )

        checkpoint_n_cats = None

        if (
            isinstance(model_state, dict)
            and "subcenters" in model_state
        ):
            try:
                checkpoint_n_cats = int(
                    model_state["subcenters"].shape[0]
                )
            except Exception:
                checkpoint_n_cats = None

        if (
            checkpoint_n_cats is not None
            and checkpoint_n_cats != int(n_cats)
        ):
            raise RuntimeError(
                "Model/task class-count mismatch while loading checkpoint. "
                f"checkpoint_n_cats={checkpoint_n_cats}, "
                f"dataset_n_cats={n_cats}, "
                f"task={_args.task}, "
                f"dataset={_args.path}, "
                f"model_path={model_path}. "
                "This usually means a model from another task/label scheme "
                "was selected."
            )

        if selected_is_cnn_mlp:
            cnn_mlp_variant = _cnn_mlp_variant_from_artifact(model_path, model_state)
            model = _build_cnn_mlp_checkpoint_model(
                cnn_mlp_variant,
                _args.model_name,
                n_cats,
                _args.new_size,
            )
        else:
            model = Net(
                _args.device,
                embedding_version=_embedding_version(model_state, _args.model_name),
                n_cats=n_cats,
                n_batches=n_batches,
                model_name=_args.model_name,
                is_stn=0,
                n_subcenters=n_batches,
            )

        model.load_state_dict(model_state)
        model.to(_args.device)
        model.eval()

        if selected_is_cnn_mlp:
            shap_model = _build_cnn_mlp_checkpoint_model(
                cnn_mlp_variant,
                _args.model_name,
                n_cats,
                _args.new_size,
            )
        else:
            shap_model = Net_shap(
                _args.device,
                n_cats=n_cats,
                n_batches=n_batches,
                model_name=_args.model_name,
                is_stn=0,
                n_subcenters=n_batches,
            )

        shap_model.load_state_dict(model_state)
        shap_model.to(_args.device)
        shap_model.eval()

    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
        is_oom = (
            isinstance(e, torch.cuda.OutOfMemoryError)
            or "out of memory" in str(e).lower()
        )

        if not is_oom:
            raise

        print(
            "Warning: GPU OOM during model loading. "
            "Falling back to CPU."
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _args.device = "cpu"

        cpu_state = torch.load(
            model_path,
            map_location="cpu",
        )

        if selected_is_cnn_mlp:
            cnn_mlp_variant = _cnn_mlp_variant_from_artifact(model_path, cpu_state)
            model = _build_cnn_mlp_checkpoint_model(
                cnn_mlp_variant,
                _args.model_name,
                n_cats,
                _args.new_size,
            )
        else:
            model = Net(
                "cpu",
                embedding_version=_embedding_version(cpu_state, _args.model_name),
                n_cats=n_cats,
                n_batches=n_batches,
                model_name=_args.model_name,
                is_stn=0,
                n_subcenters=n_batches,
            )

        model.load_state_dict(cpu_state)
        model.to("cpu")
        model.eval()

        if selected_is_cnn_mlp:
            shap_model = _build_cnn_mlp_checkpoint_model(
                cnn_mlp_variant,
                _args.model_name,
                n_cats,
                _args.new_size,
            )
        else:
            shap_model = Net_shap(
                "cpu",
                n_cats=n_cats,
                n_batches=n_batches,
                model_name=_args.model_name,
                is_stn=0,
                n_subcenters=n_batches,
            )

        shap_model.load_state_dict(cpu_state)
        shap_model.to("cpu")
        shap_model.eval()

    # ---------------------------------------------------------
    # Load prototypes
    # ---------------------------------------------------------
    if selected_is_cnn_mlp:
        prototypes = {"combined": {}, "class": {}, "batch": {}}
    else:
        with open(proto_path, "rb") as f:
            proto_obj = pickle.load(f)

        prototypes = {
            "combined": proto_obj.prototypes,
            "class": proto_obj.class_prototypes,
            "batch": proto_obj.batch_prototypes,
        }

    return (
        model,
        shap_model,
        prototypes,
        _args.new_size,
        _args.device,
        data,
        unique_labels,
        unique_batches,
        data_getter,
        resolved_k,
    )


def load_model_and_prototypes(_args):
    """Load trained model, SHAP model, prototypes and dataset setup."""
    n_neighbors = _safe_positive_int(
        getattr(_args, "n_neighbors", None),
        default=1,
    )

    _args.n_neighbors = n_neighbors

    res = _load_model_and_prototypes_cached(
        base_resize_size=int(getattr(_args, "base_resize_size", 64)),
        model_name=_args.model_name,
        task=_args.task,
        new_size=int(_args.new_size),
        fgsm=str(_args.fgsm),
        n_calibration=str(_args.n_calibration),
        classif_loss=str(_args.classif_loss),
        dloss=str(_args.dloss),
        prototypes_to_use=str(_args.prototypes_to_use),
        n_positives=str(_args.n_positives),
        n_negatives=str(_args.n_negatives),
        n_neighbors=n_neighbors,
        normalize=str(_args.normalize),
        dist_fct=str(_args.dist_fct),
        device=str(_args.device),
        path=str(_args.path),
        valid_dataset=str(_args.valid_dataset),
        train_datasets=str(
            getattr(_args, "train_datasets", "")
        ),
        test_dataset=str(
            getattr(_args, "test_dataset", "")
        ),
        split_config_in_path=bool(
            getattr(_args, "split_config_in_path", False)
            or getattr(_args, "_split_config_in_path", False)
        ),
        log_path=str(
            getattr(_args, "log_path", "")
            or getattr(_args, "Log Path", "")
        ),
    )

    # Sync resolved k back to caller args.
    try:
        _args.n_neighbors = res[9]
    except Exception:
        pass

    return (
        res[0],
        res[1],
        res[2],
        res[3],
        res[4],
        res[5],
        res[6],
        res[7],
        res[8],
    )


# @st.cache_resource
def load_model_for_log_path(
    log_path: str,
    model_name: str,
    device: str = "cpu",
):
    """
    Load a single model directly from a log path.

    Used by the Ensemble tab.

    Supports both:
        model.pth
        best_model.pth

    Args:
        log_path: Full path to model logs
        model_name: Model architecture name
        device: Target device ('cpu' or 'cuda')

    Returns:
        Loaded model in eval mode, or None on error.
    """
    try:
        model_path = _find_model_file(log_path)

        if not os.path.exists(model_path):
            return None

        state_dict = torch.load(
            model_path,
            map_location=device,
        )

        # Infer architecture dimensions from checkpoint.
        n_batches = None
        n_subcenters = None
        n_cats = None

        if "subcenters" in state_dict:
            subcenters_shape = state_dict["subcenters"].shape

            n_cats = subcenters_shape[0]
            n_subcenters = subcenters_shape[1]

        if "dann.weight" in state_dict:
            n_batches = state_dict["dann.weight"].shape[0]

        # Safe fallbacks.
        if n_cats is None:
            n_cats = 2

        if n_batches is None:
            n_batches = 4

        if n_subcenters is None:
            n_subcenters = 4

        model = Net(
            device,
            embedding_version=_embedding_version(state_dict, model_name),
            n_cats=n_cats,
            n_batches=n_batches,
            model_name=model_name,
            is_stn=0,
            n_subcenters=n_subcenters,
        )

        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        return model

    except Exception as e:
        print(
            f"Error loading model from {log_path}: {e}"
        )

        return None


def clear_cached_model():
    """Clear cached model resources."""
    for obj in (
        _load_model_and_prototypes_cached,
        resolve_model_paths,
        load_model_for_log_path,
    ):
        try:
            obj.clear()
        except Exception:
            pass


def resolve_model_id(
    model_name=None,
    complete_log_path=None,
    model_id=None,
):
    """
    Resolve a stable model identifier from available model fields.

    Used by analysis.py to determine which model/result entry is active.
    """
    if (
        model_id is not None
        and str(model_id).strip()
    ):
        return str(model_id)

    if (
        model_name is not None
        and str(model_name).strip()
    ):
        return str(model_name)

    if (
        complete_log_path is not None
        and str(complete_log_path).strip()
    ):
        return os.path.basename(
            str(complete_log_path).rstrip("/")
        )

    return "unknown_model"


def _embedding_version(state, model_name):
    weight = state.get('dann.weight')
    if weight is not None and str(model_name).startswith(('densenet','efficientnet','vit','vgg')):
        return 'penultimate_v2' if weight.shape[1] != 1000 else 'legacy'
    return 'legacy'
