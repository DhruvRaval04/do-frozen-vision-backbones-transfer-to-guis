"""One-shot: put the local HF token into a PRIVATE Kaggle dataset (dhruvraval04/hf-token)
so CLI-pushed kernels can authenticate to HF (Kaggle secrets don't reach API-pushed runs).

Run:  python C:\\Users\\dhruv\\vlm\\setup_hf_token_dataset.py
The token value is never printed. Delete this file after it succeeds if you like.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from huggingface_hub import get_token

tok = get_token()
assert tok, "No HF token found in the local credential store (huggingface-cli login first)."

d = Path(tempfile.mkdtemp()) / "hf_token_ds"
d.mkdir()
(d / "HF_TOKEN.txt").write_text(tok)
(d / "dataset-metadata.json").write_text(
    json.dumps(
        {"title": "hf-token", "id": "dhruvraval04/hf-token", "licenses": [{"name": "CC0-1.0"}]},
        indent=2,
    )
)

try:
    subprocess.run(["kaggle", "datasets", "create", "-p", str(d)], check=True)
finally:
    shutil.rmtree(d.parent, ignore_errors=True)

print("\nDone: private dataset dhruvraval04/hf-token created; local staging deleted.")
