"""Versioned inductive evaluation contract shared by training and reporting."""
from pathlib import Path
import hashlib
import json
import re

PROTOCOL = 'patient_inductive_v2'
PATIENT = re.compile(r'^(0*\d+)-[DG](?:\d+)?-', re.I)


def patient_id(name):
    match = PATIENT.match(str(name))
    if not match:
        raise ValueError(f'Cannot derive target patient ID: {name!r}')
    return str(int(match.group(1)))


def validate_infos(infos, require_support_classes=True):
    """Reject ambiguous identities, cross-split patients and missing classes."""
    if infos['name'].duplicated().any():
        raise ValueError('Duplicate image names in infos.csv; deduplicate before training')
    target = infos[infos['dataset'].eq('inference')].copy()
    target['subject_id'] = target['name'].map(patient_id)
    active = target[target['group'].isin(['train', 'valid', 'test'])]
    if active.groupby('subject_id')['group'].nunique().gt(1).any():
        raise ValueError('Patient overlap between support, validation and test')
    support = target[target['group'].eq('train')]
    classes = set(infos.loc[infos['group'].eq('train'), 'label'].astype(str))
    if require_support_classes and not support.empty and set(support['label'].astype(str)) != set(target['label'].astype(str)):
        raise ValueError('Target support must cover every target-domain class')
    for split in ('valid', 'test'):
        if not set(target.loc[target['group'].eq(split), 'label'].astype(str)).issubset(classes):
            raise ValueError(f'{split} contains a class absent from training')
    return {'protocol': PROTOCOL, 'support_count':len(support),
            'support_class_counts':support['label'].value_counts().to_dict(),
            'patient_overlap':False}


def provenance(args):
    root = Path(__file__).resolve().parents[3]
    sources = sorted((root / 'src/otitenet').rglob('*.py'))
    hashes = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    infos = Path(getattr(args, 'path', '')) / 'infos.csv'
    return {'evaluation_protocol':getattr(args, 'evaluation_protocol', 'legacy_unverified'),
            'source_sha256':hashes,
            'infos_sha256':hashlib.sha256(infos.read_bytes()).hexdigest() if infos.is_file() else None,
            'selection_split':'valid', 'report_splits':['valid','test']}


def write_provenance(directory, args):
    path = Path(directory) / 'evaluation_contract.json'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(provenance(args), indent=2) + '\n')


def fgsm_step(images, gradient, epsilon, normalize):
    """Pixel-space L-infinity attack, returned in the model's coordinates.

    Per-image standardized tensors do not retain their inverse transform.
    Reject them rather than silently using invalid pixel bounds.
    """
    import torch
    from otitenet.data.transforms_manifest import normalize_mode, TORCHVISION_NORMALIZE_MEAN, TORCHVISION_NORMALIZE_STD
    if epsilon < 0:
        raise ValueError('FGSM epsilon must be nonnegative')
    if gradient is None:
        raise RuntimeError('FGSM requested for an input without a loss gradient')
    mode = normalize_mode(normalize)
    if mode == 'per_image':
        raise ValueError('Pixel-space FGSM requires imagenet or no normalization; per_image has no stored inverse')
    if mode == 'imagenet':
        mean = images.new_tensor(TORCHVISION_NORMALIZE_MEAN)[None,:,None,None]
        std = images.new_tensor(TORCHVISION_NORMALIZE_STD)[None,:,None,None]
        pixels = images.detach() * std + mean
        return ((pixels + float(epsilon)*gradient.sign()).clamp(0,1)-mean).div(std).detach()
    return (images.detach()+float(epsilon)*gradient.sign()).clamp(0,1).detach()


class FixedHyperparameters:
    """Optuna-compatible fixed configuration; records exactly what was executed."""
    def __init__(self, trial, path):
        self.trial = trial
        self.values = json.loads(Path(path).read_text())
    def __getattr__(self, name):
        return getattr(self.trial, name)
    def _value(self, name):
        if name not in self.values:
            raise ValueError(f'Fixed configuration is missing {name}')
        return self.trial.suggest_categorical(name, [self.values[name]])
    def suggest_float(self, name, *args, **kwargs):
        return float(self._value(name))
    def suggest_int(self, name, *args, **kwargs):
        return int(self._value(name))
    def suggest_categorical(self, name, choices):
        value = self._value(name)
        if value not in choices:
            raise ValueError(f'Invalid fixed {name}={value!r}; expected one of {choices}')
        return value
