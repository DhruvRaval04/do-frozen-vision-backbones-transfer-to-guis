# Kaggle notebook template

Every Kaggle notebook has exactly three parts. VMs are disposable: anything not pushed to the
HF artifact repo by the persist cell is gone when the session dies.

**All settings live in `kernel-metadata.json`** (GPU, internet, private, token datasets) and are
applied on every push — no web-UI setup needed. **Accelerator is `NvidiaTeslaT4` (T4×2), never
P100:** current Kaggle torch ships no sm_60 kernels, so P100 dies with
`cudaErrorNoKernelImageForDevice` (verified, Block 0 run v5).

## 0 — Getting notebooks onto Kaggle (the pipeline)

Each kernel lives in its own folder under `notebooks/` with a `kernel-metadata.json`. All
blocks push versions of the **same kernel** (`dhruvraval04/research`) — only `code_file`
changes per folder. One-time: kaggle.com → Settings → API → *Create New Token* → save
`kaggle.json` to `~/.kaggle/`. Then:

```bash
python scripts/push_kernel.py notebooks/block1_siglip
```

Pushing queues a headless run of the new version (same as *Save & Run All*). Monitor with
`kaggle kernels status <id>`, fetch logs/output with `kaggle kernels output <id>`; runs are
also visible live in the web UI (Active Events panel / the notebook's version page).

**Auth — Kaggle Secrets do NOT reach API-pushed runs** (no secrets field exists in the push
API; verified empirically + against the metadata docs, 2026-07-14). Tokens ride in as private
Kaggle datasets listed under `dataset_sources` in every kernel-metadata.json:

- `dhruvraval04/hf-token` → `HF_TOKEN.txt` (created once via `scripts/setup_hf_token_dataset.py`)
- `dhruvraval04/gh-token` → `GH_TOKEN.txt` (read-only repo PAT for the private-repo clone)

**Mount paths differ by run type** — never hardcode them (bit us in Block 1, 2026-07-19):
headless API-pushed runs mount at `/kaggle/input/<slug>/`, interactive editor sessions at
`/kaggle/input/datasets/<owner>/<slug>/`. The setup cell's `_find_input()` globs by filename
and covers both. In interactive sessions the datasets may also need to be attached manually
once: right sidebar → Input → Add Input → Your Datasets.

Setup cells read the files, falling back to the `hugging-face` Kaggle Secret so
editor-triggered runs work too. If a token is ever rotated: recreate the dataset
(`kaggle datasets version`) and revoke the old token.

## 1 — Setup cell (identical everywhere — copy from the latest block, not from memory)

```python
import os
import sys
from pathlib import Path

# Headless runs must FAIL, never prompt (run v3 hung 97 min on a git username prompt).
os.environ["GIT_TERMINAL_PROMPT"] = "0"

# Auth rides in as private Kaggle datasets (see section 0). Mount layout differs by run
# type: /kaggle/input/<slug>/ headless, but /kaggle/input/datasets/<owner>/<slug>/ in
# interactive editor sessions (observed 2026-07-19; bit us in Block 1) -> resolve token
# files by filename, not path.
def _find_input(name):
    for pat in (f"*/{name}", f"datasets/*/{name}", f"datasets/*/*/{name}"):
        hit = next(iter(Path("/kaggle/input").glob(pat)), None)
        if hit:
            return hit
    return None

tok_file = _find_input("HF_TOKEN.txt")
if tok_file:
    os.environ["HF_TOKEN"] = tok_file.read_text().strip()
else:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("hugging-face")

# Clone OUTSIDE /kaggle/working: Kaggle captures that dir as the version's Output, and
# run v4 leaked the tokenized clone URL via repo/.git/config. /tmp is never captured.
REPO_DIR = "/tmp/repo"
clean_url = "https://github.com/DhruvRaval04/backbone-vision-study.git"
repo_url = clean_url
gh_tok = _find_input("GH_TOKEN.txt")
if gh_tok:  # private repo -> authenticated clone
    repo_url = clean_url.replace("https://", f"https://{gh_tok.read_text().strip()}@")
!rm -rf {REPO_DIR}   # a prior failed clone leaves a partial dir; clone must start clean
!git clone --depth 1 {repo_url} {REPO_DIR}
assert Path(REPO_DIR, "pyproject.toml").exists(), "clone failed — check gh-token dataset / repo access"
!git -C {REPO_DIR} remote set-url origin {clean_url}   # scrub token from .git/config
%cd {REPO_DIR}

# NO pip install of any kind for our own package: editable installs register via .pth files
# that only activate at interpreter startup (run v4 died on ModuleNotFoundError: bgs), and
# letting pip resolve requirements.txt silently re-downloads torch for 1h+ (run v3).
# sys.path is deterministic; the Kaggle image already ships every dependency — verify by
# importing, fail fast. If a block truly needs an extra package: `pip install -q --no-deps X`.
sys.path.insert(0, f"{REPO_DIR}/src")
import bgs
import huggingface_hub, numpy, torch, transformers, yaml

from huggingface_hub import login
login(token=os.environ["HF_TOKEN"])

ART_DIR = "/kaggle/working/artifacts"   # no secrets in here; fine to be captured as Output
```

## 2 — Work cells

Driven by a config file from `configs/` — no ad-hoc constants. Write outputs under
`/kaggle/working/artifacts/...` (mirrors the HF repo layout: `caches/`, `checkpoints/`,
`metrics/`, `figures/`) — and *only* outputs: `/kaggle/working` is captured as public-ish
version Output, so nothing token-shaped goes in it.

## 3 — Persist cell (run even after failures — partial caches are worth keeping)

```python
from huggingface_hub import upload_folder

upload_folder(
    repo_id=ART_REPO, repo_type="dataset",
    folder_path=ART_DIR,
    path_in_repo=".",
    commit_message="block2: siglip cifar100 pooled cache + probe metrics",
)
```

**Long jobs:** use *Save Version → Save & Run All (commit)* — runs headless in the background
(still burns GPU quota, not your evening). Chain: cache job → commit → next notebook pulls the
cache from HF. Reference throughput from Block 0: ~18 img/s on a naive single-T4 loop at
batch 128 (likely CPU-preprocess-bound) — big caching jobs need DataLoader workers + both T4s.

## 4 — New-dataset pre-flight (learned the hard way on ScreenSpot-Pro, 2026-07-22)

Two kernel launches died on things that were checkable for FREE before writing a line of loader
code (v24: author repo was raw JSON + images, no load_dataset builder; v25: a strict bbox bounds
check killed the run over ONE annotation with y1=-1). Before building a loader or spending any
GPU on a new dataset, run this checklist from your laptop — every step is a public HTTP call or a
DuckDB range-read, zero quota:

1. **List the repo's actual files**: `https://huggingface.co/api/datasets/<id>` → `siblings`.
   Raw `annotations/*.json` + image folders = no builder = load_dataset will fail. Find a parquet
   mirror (lmms-lab often has one) and PIN its revision — the split hashes filenames, so a mirror
   re-upload silently reshuffles your train/test partition.
2. **Read the schema without downloading**: `https://datasets-server.huggingface.co/info?dataset=<id>`
   → features + split sizes. Confirm the fields you plan to use exist (instruction vs
   instruction_cn, ui_type, img_size, ...). Eval-only benchmarks usually ship everything as
   split='train' — handle it, don't assume 'test' exists.
3. **Audit the annotation conventions against the data, not the README**: bbox xyxy vs xywh,
   img_size vs actual stored image dims, coordinate origin. DuckDB with httpfs does column
   projection over the parquet shards (`read_parquet(<resolve URLs>)`) without touching image
   bytes — check EVERY row's boxes against bounds in seconds.
4. **Budget for annotation noise**: real benchmarks contain a few out-of-bounds/degenerate labels
   (Pro: exactly 1 of 1581 boxes, y1=-1). Format-detection asserts need a small tolerance
   (~max(4px, 0.5%)) so one noisy row doesn't read as format ambiguity; still hard-fail on
   genuine ambiguity, and PRINT whatever you clamp (no silent fixes).
5. **Check image sizes before loading eagerly**: 4K screenshots x thousands of rows = tens of GB
   decoded. Lazy-decode (see `_LazyScreens` in `src/bgs/data/screenspot.py`) or cap RAM some other
   way, and put multi-GB caches in /tmp (NOT /kaggle/working — output quota + upload time).

Doing all five takes ~15 minutes and would have saved two kernel round-trips. The runtime loader
should still re-verify conventions (formats can differ between mirrors) — the pre-flight makes
failures cheap, the runtime asserts make silent corruption impossible.
