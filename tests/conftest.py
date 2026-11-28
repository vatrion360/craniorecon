import os
import sys
from pathlib import Path

os.environ.setdefault("CRANIO_LANG", "ro")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
