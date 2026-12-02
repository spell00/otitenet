"""Stable reporting identities for training protocols, independent of heads."""
import re


def training_variant(row):
    values = {str(k): str(v).strip() for k, v in dict(row).items()
              if v is not None and str(v).strip().lower() not in ('', 'nan', 'none')}
    provenance = ' '.join(values.get(k, '') for k in (
        'run_tag', 'exp ID', 'exp_id', 'Log Path', 'Source Run Path'))
    tagged = re.search(r'_V(.+?)(?:_R\d+_CV\d+)?_P0p\d+', provenance, re.I)
    variant = tagged.group(1).lower() if tagged else values.get('Variant', values.get('variant', '')).lower()
    loss = values.get('Classif_Loss', values.get('classif_loss', '')).lower()
    mode = values.get('Support Triplet Mode', values.get('support_triplet_mode', '')).lower()
    epochs = values.get('Support Final Epochs', values.get('support_final_epochs', ''))
    if variant.startswith('siamese_'):
        variant = variant[len('siamese_'):]
    if variant in ('triplet_mlp', 'softmax_contrastive_mlp', 'matching_networks'):
        return variant
    if loss in ('triplet_mlp', 'softmax_contrastive_mlp'):
        return loss
    if variant in ('support_only', 'support_anchor', 'support_any', 'cnn_transfer_support_final'):
        return variant
    try:
        enabled = float(epochs) != 0
    except (ValueError, TypeError):
        enabled = False
    if enabled:
        calibration = values.get('N_Calibration', values.get('n_calibration', ''))
        if calibration in ('0', '0.0'):
            return ''
        return mode if mode in ('support_only', 'support_anchor', 'support_any') else 'support_final'
    return ''


def variant_architecture(base, row):
    variant = training_variant(row)
    return f'{base} / {variant}' if variant else base
