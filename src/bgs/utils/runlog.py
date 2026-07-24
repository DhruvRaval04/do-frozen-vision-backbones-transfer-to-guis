"""Append-only metrics log. One JSON object per line -> results/metrics.jsonl,
mirrored to the HF artifact repo.

Two robustness features added 2026-07-20 after a concurrency incident (two
Kaggle kernels wrote the same repo; upload_folder OVERWRITES metrics.jsonl, so
one run's entries clobbered another's, and provenance was ambiguous):

  - seed_metrics_from_hf(): pull the remote metrics.jsonl into the local file
    BEFORE logging, so every upload is a superset (no clobber).
  - git SHA stamped on every record, so you can always tell which code version
    produced a number (squash-DINOv2 vs processor-DINOv2, etc.).
"""

import json
import subprocess
import time
from pathlib import Path


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def log_metrics(path: str | Path, config: dict, **metrics) -> None:
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git": _git_sha(),        # provenance: which code produced this number
        "config": config,
        **metrics,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def seed_metrics_from_hf(local_path: str | Path, repo_id: str,
                         repo_type: str = "dataset") -> None:
    """Copy the remote metrics.jsonl into local_path if it isn't there yet, so
    subsequent appends + an upload_folder produce a SUPERSET instead of
    clobbering other runs' entries. No-op if the remote file doesn't exist."""
    local_path = Path(local_path)
    if local_path.exists():
        return
    from huggingface_hub import hf_hub_download

    try:
        remote = hf_hub_download(repo_id, "metrics/metrics.jsonl",
                                 repo_type=repo_type, force_download=True)
    except Exception:
        return  # first run ever — nothing to seed
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(Path(remote).read_text(encoding="utf-8"), encoding="utf-8")


def dedupe_latest(path: str | Path) -> None:
    """Collapse a metrics.jsonl to one entry per (experiment, limit), keeping
    the newest ts. Use after re-running an experiment so stale (e.g. buggy-run)
    entries don't linger. Preserves non-'mean' rows (gate/probs) as-is."""
    path = Path(path)
    if not path.exists():
        return
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    latest, passthrough = {}, []
    for r in rows:
        if "mean" in r and "experiment" in r:
            key = (r["experiment"], r.get("limit"))
            if key not in latest or r.get("ts", "") >= latest[key].get("ts", ""):
                latest[key] = r
        else:
            passthrough.append(r)
    with path.open("w", encoding="utf-8") as f:
        for r in passthrough + list(latest.values()):
            f.write(json.dumps(r) + "\n")
