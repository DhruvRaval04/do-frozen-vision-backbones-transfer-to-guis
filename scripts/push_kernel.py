"""Push a notebook folder to Kaggle as a private GPU kernel.

Usage:
    python scripts/push_kernel.py notebooks/block0_plumbing

Requires the Kaggle CLI configured once: kaggle.com -> Settings -> API ->
"Create New Token", save the downloaded kaggle.json to ~/.kaggle/kaggle.json.

Fills the KAGGLE_USERNAME placeholder in kernel-metadata.json from the CLI
config, then runs `kaggle kernels push`. Re-running pushes a new version of
the same kernel — that's the whole update pipeline.
"""

import json
import re
import subprocess
import sys
from pathlib import Path


def kaggle_username() -> str:
    out = subprocess.run(
        ["kaggle", "config", "view"], capture_output=True, text=True, check=True
    ).stdout
    m = re.search(r"username[:=]\s*(\S+)", out)
    if not m or m.group(1).lower() in ("none", "null"):
        sys.exit("Kaggle CLI has no username — put kaggle.json in ~/.kaggle/ first.")
    return m.group(1)


def main() -> None:
    folder = Path(sys.argv[1])
    meta_path = folder / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text())

    if meta["id"].startswith("KAGGLE_USERNAME/"):
        meta["id"] = f"{kaggle_username()}/{meta['id'].split('/', 1)[1]}"
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        print(f"kernel id -> {meta['id']}")

    subprocess.run(["kaggle", "kernels", "push", "-p", str(folder)], check=True)
    print(f"\npushed: https://www.kaggle.com/code/{meta['id']}")
    print("status: kaggle kernels status", meta["id"])


if __name__ == "__main__":
    main()
