"""conftest.py - shared test setup: make the package importable and keep every test OFFLINE (free and repeatable)."""
import os
import sys
from pathlib import Path

os.environ["SANKALP_LLM_MODE"] = "offline"          # tests never call a model
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
