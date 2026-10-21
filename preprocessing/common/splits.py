"""Subject-level train/val/test assignment, stored as a committed JSON so every run uses the same split.

    {"dataset": "physionet", "seed": 0, "train": [...], "val": [...], "test": [...]}

A subject is never split across files: every recording of a subject lands in the same split.
"""
import json
import random
from pathlib import Path

SPLITS = ("train", "val", "test")


def random_split(subjects, val_frac, test_frac, seed):
    subjects = sorted(set(subjects))
    random.Random(seed).shuffle(subjects)
    n_test = int(round(len(subjects) * test_frac))
    n_val = int(round(len(subjects) * val_frac))
    if test_frac > 0:
        n_test = max(1, n_test)
    if val_frac > 0:
        n_val = max(1, n_val)
    out = {"test": subjects[:n_test], "val": subjects[n_test:n_test + n_val], "train": subjects[n_test + n_val:]}
    return {k: sorted(v) for k, v in out.items()}


def all_to(split, subjects):
    out = {s: [] for s in SPLITS}
    out[split] = sorted(set(subjects))
    return out


def load_or_make(path, dataset, subjects, make):
    """Read `path` if it exists (and check it covers every subject found), else draw one with `make()` and write it."""
    path = Path(path)
    subjects = set(subjects)
    if path.exists():
        spec = json.loads(path.read_text())
        seen = {}
        for s in SPLITS:
            for g in spec.get(s, []):
                if g in seen:
                    raise ValueError(f"{path}: subject {g!r} is in both {seen[g]!r} and {s!r}")
                seen[g] = s
        missing = sorted(subjects - set(seen))
        if missing:
            raise SystemExit(f"{path}: {len(missing)} subject(s) not assigned to a split: {missing[:10]}")
        return seen, spec
    spec = make()
    spec = {"dataset": dataset, **spec}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=1))
    print(f"wrote new split file {path}")
    return {g: s for s in SPLITS for g in spec[s]}, spec
