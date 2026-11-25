"""export_graph.py - writes the compiled LangGraph as a Mermaid diagram to docs/graph.mmd (paste it into https://mermaid.live to see it).

Run from the project root:   python scripts/export_graph.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("SANKALP_LLM_MODE", "offline")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sankalp.graph import mermaid  # noqa: E402

if __name__ == "__main__":
    out = ROOT / "docs" / "graph.mmd"
    out.write_text(mermaid())
    print("wrote", out)
