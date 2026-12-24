import os
import sys
import tempfile
from pathlib import Path

os.environ["NEURAL_DB"] = str(Path(tempfile.mkdtemp()) / "test.db")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
