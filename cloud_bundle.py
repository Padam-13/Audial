"""Portable, validated 12-stem session exchange for interactive GPU notebooks.

The archive carries real model output, not model weights or executable files.
Imported provenance is a claim from the producer, not proof of model execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import engine

SCHEMA = "audial.stems.v1"
MAX_SECONDS = 60
MAX_WAV_BYTES = engine.SR * MAX_SECONDS * 2 * 4 + 65536
MAX_MANIFEST_BYTES = 16384
AUDIO_NAMES = ("mix.wav", *(name + ".wav" for name in engine.DEFORMER_NAMES))
MAX_BUNDLE_BYTES = len(AUDIO_NAMES) * MAX_WAV_BYTES + MAX_MANIFEST_BYTES + 65536
BACKENDS = ("deformer_s", "deformer_m")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _audio(path, frames=None):
    sr, x = engine.read_wav(path)
    if sr != engine.SR or x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("Bundle WAVs must be mono/stereo at 44.1 kHz.")
    if not engine.SR // 4 <= len(x) <= MAX_SECONDS * engine.SR:
        raise ValueError(f"Bundle duration must be 0.25–{MAX_SECONDS} seconds.")
    if frames is not None and len(x) != frames:
        raise ValueError("Bundle contains mismatched track lengths.")
    return x


def write_bundle(output, original, stems, *, backend, elapsed, filename,
                 requested_backend=None, device=None, upstream_revision=None):
    """Write a versioned archive from aligned WAV files. No inference occurs here."""
    if backend not in BACKENDS or set(stems) != set(engine.DEFORMER_NAMES):
        raise ValueError("Expected all twelve DeFormer instrument-family outputs.")
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid elapsed time.")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    x = _audio(original)
    total_frames = len(x)
    paths = {"mix.wav": Path(original), **{n + ".wav": Path(p) for n, p in stems.items()}}
    manifest = {
        "schema": SCHEMA, "filename": Path(filename).name[:150],
        "model": backend, "requested_model": requested_backend or backend,
        "inference_seconds": float(elapsed), "sample_rate": engine.SR, "frames": total_frames,
        "device": str(device or "auto")[:64], "upstream_revision": str(upstream_revision or "")[:64],
        "low_memory_mode": engine.low_vram_enabled(),
        "sha256": {},
    }
    # Stream files via ZipFile; hashes and frame lengths are checked independently.
    for name, path in paths.items():
        if path.stat().st_size > MAX_WAV_BYTES:
            raise ValueError("Bundle WAV exceeds the supported size.")
        if name != "mix.wav":
            _audio(path, total_frames)
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024*1024), b""):
                digest.update(block)
        manifest["sha256"][name] = digest.hexdigest()
    with tempfile.NamedTemporaryFile(prefix=".audial-", suffix=".zip", dir=output.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        # Audio often compresses poorly; avoid costly compression on the GPU runtime.
        with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_STORED) as z:
            z.writestr("manifest.json", json.dumps(manifest, indent=2, allow_nan=False))
            for name, path in paths.items():
                z.write(path, name)
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        os.replace(temp_path, output)
    finally:
        temp_path.unlink(missing_ok=True)
    return manifest


def read_bundle(path, work, progress=lambda v: None):
    """Accept only the fixed schema and exact files. Never extract arbitrary paths."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    if Path(path).stat().st_size > MAX_BUNDLE_BYTES:
        raise ValueError("Stem bundle is too large.")
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
            expected = {"manifest.json", *AUDIO_NAMES}
            if len(infos) != len(expected) or {i.filename for i in infos} != expected:
                raise ValueError("Bundle must contain manifest.json, mix.wav and exactly twelve named WAVs.")
            for info in infos:
                max_size = MAX_MANIFEST_BYTES if info.filename == "manifest.json" else MAX_WAV_BYTES
                if (info.is_dir() or info.flag_bits & 1 or info.file_size > max_size
                        or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise ValueError("Unsupported or oversized archive member.")
            manifest = json.loads(z.read("manifest.json"))
            if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
                raise ValueError("Unrecognized Audial bundle version.")
            model = manifest.get("model")
            requested_model = manifest.get("requested_model", model)
            frames = manifest.get("frames")
            elapsed = manifest.get("inference_seconds")
            hashes = manifest.get("sha256")
            if (model not in BACKENDS or requested_model not in (*BACKENDS, "adaptive")
                    or (requested_model != "adaptive" and requested_model != model)
                    or manifest.get("sample_rate") != engine.SR or type(frames) is not int
                    or not engine.SR // 4 <= frames <= engine.SR * MAX_SECONDS
                    or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0
                    or not isinstance(hashes, dict) or set(hashes) != set(AUDIO_NAMES)):
                raise ValueError("Invalid Audial bundle metadata.")
            audio = {}
            for i, name in enumerate(AUDIO_NAMES):
                info = z.getinfo(name)
                with z.open(info) as src:
                    raw = src.read(MAX_WAV_BYTES + 1)
                if len(raw) != info.file_size or len(raw) > MAX_WAV_BYTES or _sha(raw) != hashes[name]:
                    raise ValueError(f"Checksum or length mismatch for {name}.")
                p = work / name  # name is a fixed allowlisted constant
                p.write_bytes(raw)
                audio[name] = _audio(p, frames)
                p.unlink()
                progress((i+1)/len(AUDIO_NAMES))
    except (zipfile.BadZipFile, json.JSONDecodeError, UnicodeError, EOFError, TypeError, KeyError) as e:
        raise ValueError("Invalid or corrupt Audial stem bundle.") from e
    meta = {
        "model": model, "requested_model": requested_model,
        "inference_seconds": float(elapsed),
        "filename": Path(str(manifest.get("filename") or "Imported recording")).name[:150],
        "device": str(manifest.get("device", "reported unknown"))[:64],
        "upstream_revision": str(manifest.get("upstream_revision", ""))[:64],
        "low_memory_mode": manifest.get("low_memory_mode") is True,
    }
    return audio.pop("mix.wav"), {name: audio[name+".wav"] for name in engine.DEFORMER_NAMES}, meta


def separate_to_bundle(source, output, backend="deformer_s"):
    """Run the actual configured DeFormer checkpoint and export all aligned stems."""
    if backend not in (*BACKENDS, "adaptive"):
        raise ValueError("Only DeFormer neural models can produce cloud bundles.")
    source = Path(source).resolve()
    if source.stat().st_size > 100 * 1024 * 1024:
        raise ValueError("Input recording is over 100 MB.")
    with tempfile.TemporaryDirectory(prefix="audial-inference-") as tmp:
        work = Path(tmp)
        mix = work / "mix.wav"
        x = engine.decode(source, mix)
        if len(x) > MAX_SECONDS * engine.SR:
            raise ValueError(f"Cloud notebook recordings are capped at {MAX_SECONDS} seconds.")
        feats = engine.spectral_features(x) if backend == "adaptive" else None
        print("Running the configured DeFormer checkpoint…", flush=True)
        stems, chosen, elapsed = engine.separate(mix, x, backend, work / "model-output", feats)
        paths = {}
        for name, a in stems.items():
            paths[name] = work / (name + ".wav")
            engine.write_wav(paths[name], a)
        return write_bundle(output, mix, paths, backend=chosen, elapsed=elapsed,
                            filename=source.name, requested_backend=backend,
                            device=engine.inference_device(), upstream_revision=os.environ.get("DEFORMER_REVISION"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument("--model", choices=(*BACKENDS, "adaptive"), default="deformer_s")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    manifest = separate_to_bundle(args.audio, args.output, args.model)
    print(f"Exported twelve {manifest['model']} stems to {args.output}", flush=True)


if __name__ == "__main__":
    main()
