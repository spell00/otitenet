#!/usr/bin/env python3
"""Space-safe mirror de-duplication of completed OtiteNet grid jobs.

Replaces byte-identical best_models mirrors with hardlinks to already completed
source run artifacts. Both paths remain valid. Never touches active runs or
metadata/predictions with differing content. No training code is modified.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path("/home/simon/otitenet")
TASKS = ("four_classes_full_20261019", "binary_wax_normal_exhaustive_20261020")
NAMES = (
    "model.pth", "train_encodings.npz", "valid_encodings.npz", "test_encodings.npz",
    "prototypes.pkl", "sample_weights.pkl",
)
LOG = ROOT / "paper_outputs" / "grid_artifact_dedup_log.jsonl"


def sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.digest()


def eligible_runs(task: str) -> set[Path]:
    p = ROOT / "paper_outputs" / task
    fn = p / "candidate_calibration_and_retention.json"
    if not fn.is_file(): return set()
    index = json.loads(fn.read_text())
    runs = set()
    for x in index:
        if not (p / "jobs" / (x["name"] + ".done.json")).is_file():
            continue
        runs.update(Path(z).resolve() for z in x["run_directories"])
    return runs


def run_once() -> dict:
    stats = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "linked_files": 0, "bytes_saved": 0,
             "missing": 0, "different": 0, "failures": []}
    for task in TASKS:
        allowed = eligible_runs(task)
        mirror_root = ROOT / "logs" / "best_models" / task
        if not mirror_root.exists(): continue
        for mf in mirror_root.rglob("run_metadata.json"):
            try:
                metadata = json.loads(mf.read_text())
                source_text = metadata.get("complete_log_path")
                if not source_text: continue
                source = Path(source_text)
                if not source.is_absolute(): source = ROOT / source
                source = source.resolve()
                if source not in allowed: continue
                for name in NAMES:
                    original, mirror = source / name, mf.parent / name
                    if not original.is_file() or not mirror.is_file():
                        stats["missing"] += 1
                        continue
                    s,t = original.stat(),mirror.stat()
                    if s.st_dev != t.st_dev or s.st_ino == t.st_ino:
                        continue
                    if s.st_size != t.st_size or sha(original) != sha(mirror):
                        stats["different"] += 1
                        continue
                    scratch = mirror.with_name(mirror.name + ".dedup." + str(os.getpid()))
                    try:
                        os.link(original,scratch)
                        os.replace(scratch,mirror)
                    finally:
                        scratch.unlink(missing_ok=True)
                    stats["linked_files"] += 1
                    stats["bytes_saved"] += s.st_size
            except Exception as exc:
                stats["failures"].append({"metadata": str(mf), "error": str(exc)})
    LOG.parent.mkdir(parents=True,exist_ok=True)
    with LOG.open("a") as fd:
        fd.write(json.dumps(stats) + "\n")
    return stats


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--watch",action="store_true")
    parser.add_argument("--seconds",type=int,default=600)
    args=parser.parse_args()
    while True:
        print(json.dumps(run_once()),flush=True)
        if not args.watch: break
        time.sleep(max(60,args.seconds))
