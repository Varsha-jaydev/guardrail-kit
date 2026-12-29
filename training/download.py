"""Download the public datasets at pinned revisions: ``python training/download.py``.

Checksums are verified, so everyone trains and evaluates on the same bytes.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
MANIFEST = HERE / "datasets.json"


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, dataset in manifest.items():
        for file in dataset["files"]:
            target = DATA / name / Path(file["path"]).name
            if not target.exists():
                url = (
                    f"https://huggingface.co/datasets/{dataset['repo']}/resolve/"
                    f"{dataset['revision']}/{file['path']}"
                )
                with urllib.request.urlopen(url, timeout=60) as response:
                    content = response.read()
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest != file["sha256"]:
                print(f"checksum mismatch: {target} has {digest}", file=sys.stderr)
                return 1
            print(f"ok {target.relative_to(HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
