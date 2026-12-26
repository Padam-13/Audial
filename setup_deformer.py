"""Download the official S/M checkpoints and verify the published SHA-256 sums."""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

UPSTREAM_REPO = "facebook/DeFormer"
ROOT = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def checksums(text):
    result = {}
    for line in text.splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(.+?)\s*", line.strip())
        if match:
            result[Path(match.group(2)).name] = match.group(1).lower()
    return result


def download(models, destination):
    from huggingface_hub import HfApi, hf_hub_download
    dest = Path(destination).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    revision = HfApi().model_info(UPSTREAM_REPO).sha
    receipt = Path(hf_hub_download(UPSTREAM_REPO, "checksums.sha256", revision=revision))
    expected = checksums(receipt.read_text())
    for key in models:
        name = f"deformer_{key}.pt"
        if name not in expected:
            raise RuntimeError(f"No published checksum for {name}.")
        target = dest / name
        if target.is_file():
            if sha256(target) != expected[name]:
                raise RuntimeError(f"Existing {target} has the wrong checksum. Move it aside before downloading.")
        else:
            path = Path(hf_hub_download(UPSTREAM_REPO, name, revision=revision, local_dir=dest))
            if path != target or sha256(path) != expected[name]:
                raise RuntimeError(f"Checkpoint checksum mismatch: {name}. Do not run it.")
        print(f"Verified {name}: {expected[name]} (HF revision {revision})", flush=True)
    return revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", choices=("s", "m", "both"), default="s")
    parser.add_argument("--output", type=Path, default=ROOT/"models")
    args = parser.parse_args()
    print("DeFormer model license: CC BY-NC 4.0 (non-commercial use only).", flush=True)
    download(("s", "m") if args.models == "both" else (args.models,), args.output)
    print(f"Verified checkpoint(s) saved in {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
