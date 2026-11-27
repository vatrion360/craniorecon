"""Where the program finds its data. Each item has the layout of the published package first (craniorecon-v1)
and the layout of the original working folder second, so the same code runs in both."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def first(*cands) -> Path:
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    return Path(cands[0])


SSM_ROOT = first(ROOT / "models/ssm", ROOT / "results/08_ssm")                       # statistical shape models
BP3D = first(ROOT / "data/bodyparts3d", ROOT / "bodyparts3d")                         # BodyParts3D skull bones
LIB = first(ROOT / "data/mug500_library", ROOT / "results/05_completare/biblioteca")  # MUG500+ templates (optional)
OSTEO = first(os.environ.get("CRANIO_OSTEOWARE", ""), ROOT / "third_party/osteoware",
              ROOT / "RESOURCES/Osteoware 240-37/Osteoware")                         # Osteoware tables (not shipped)
