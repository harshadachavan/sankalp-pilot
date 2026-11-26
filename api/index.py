"""api/index.py - the web API (FastAPI). This one file is what Vercel runs as a serverless function.

Routes
  GET  /api/health   -> is the app alive? (the panel and Vercel uptime checks call this)
  GET  /api/samples  -> ready-made example inputs for the screen (from checks/check_set.csv)
  POST /api/run      -> run ONE request through the LangGraph workflow and return the result

The page itself (public/index.html) is served by Vercel as a static file. Locally, `uvicorn api.index:app` also serves it.
The API key is read from the environment (OPENROUTER_API_KEY) and is never in the code. No key = the offline reader/explainer runs.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

# make `import sankalp` work whether this runs locally (repo root) or on Vercel
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, Request             # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel                   # noqa: E402

from sankalp import config as C                  # noqa: E402
from sankalp.graph import run                    # noqa: E402
from sankalp.llm import model_available         # noqa: E402

app = FastAPI(title="Project Sankalp pilot", version="1.0",
              description="One LangGraph workflow: claims, tracking, stock and scheme checks. Read only. A named person decides.")


@app.middleware("http")
async def normalise_path(request: Request, call_next):
    """Vercel hands the function the REWRITE TARGET ('/api/index'), not the address the browser asked for.
    vercel.json therefore passes the original path in the query string (?__p=health). Put it back here so the
    normal routes match. Locally the path is already right and nothing changes."""
    scope = request.scope
    path = scope.get("path", "")
    if path.startswith("/api/index"):
        pairs = [kv for kv in scope.get("query_string", b"").decode().split("&") if kv]
        original = next((kv[len("__p="):] for kv in pairs if kv.startswith("__p=")), None)
        scope["query_string"] = "&".join(kv for kv in pairs if not kv.startswith("__p=")).encode()
        scope["path"] = ("/api/" + original.lstrip("/")) if original else (path[len("/api/index"):] or "/")
    return await call_next(request)


@app.exception_handler(404)
async def not_found(request: Request, exc):
    """A 404 that says which path the server saw, so a deploy problem can be diagnosed from the browser."""
    return JSONResponse(status_code=404, content={"detail": "Not Found", "path_seen": request.scope.get("path"),
                                                   "try": ["/api/health", "/api/samples", "/"]})


class RunRequest(BaseModel):
    """What the screen sends: the task (screen button), the pasted text or id, and optional filters."""
    task: str                                  # claim | track | stock | scheme
    input: str = ""                            # pasted email text, EML-id, claim number or JSON register row
    params: Optional[Dict[str, Any]] = None    # filters: cnf_code, sku_code, batch_no, invoice_no, stockist_code, received_date ...


@app.get("/api/health")
@app.get("/health")
def health() -> Dict[str, Any]:
    """Liveness check. Also says whether an OpenRouter key is set (never the key itself).
    `ok` and `model_key_set` are the two fields the Build and Deploy Guide (step 5) tells you to look for."""
    return {"ok": True, "model_key_set": bool(os.environ.get("OPENROUTER_API_KEY")), "status": "ok", "llm_mode": "model" if model_available() else "offline", "model": C.MODEL_NAME if model_available() else None,
            "as_of": C.AS_OF_DATE.isoformat(), "tasks": list(C.TASKS), "read_only": True}


@app.get("/api/samples")
@app.get("/samples")
def samples() -> Dict[str, Any]:
    """Example inputs for the screen: one click loads a real record (typical, awkward, needs-a-person)."""
    path = ROOT / "checks" / "check_set.csv"
    out = []
    if path.exists():
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                out.append({"id": r["case_id"], "task": r["task"], "input": r["input"], "params": json.loads(r["params"]) if r["params"] else {},
                            "line": r["line"], "expected": r["expected_decision"], "why": r["why"], "source": r["source"]})
    return {"samples": out}


@app.post("/api/run")
@app.post("/run")
def run_request(req: RunRequest):
    """Run one request. A plain error message (never a stack trace, never a guess) is returned if something goes wrong."""
    if req.task not in C.TASKS:
        return JSONResponse(status_code=400, content={"error": "Unknown task '%s'. Use one of: %s." % (req.task, ", ".join(C.TASKS))})
    try:
        return run(req.task, req.input, req.params or {})
    except Exception as exc:  # keep the screen usable; log the detail on the server
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": "The check could not finish (%s). Nothing was changed; try again or ask a person." % type(exc).__name__})


@app.get("/")
def home():
    """Local use only: on Vercel the static page in /public is served before this route is reached."""
    return FileResponse(ROOT / "public" / "index.html")
