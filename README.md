# Audial — Audio Source Separation Lab

Audial is a local, research-oriented audio workbench inspired by **DeFormer: Latent-Based Music Source Separation Beyond Four Stems** (Tal & Adi, 2026). It combines an original classical signal-processing implementation, a multitrack audio interface, optional pretrained neural inference, and a reproducible adaptive-routing experiment.

## What works

- Import local WAV, MP3, FLAC, M4A and other FFmpeg-supported recordings (maximum 180 seconds and 100 MB).
- Decode to stereo PCM at 44.1 kHz; compute normalized spectral entropy, centroid, spectral flux and RMS.
- CPU DSP baseline: stereo-linked time–frequency soft masks, harmonic/percussive median filters, low-frequency partition and exact residual reconstruction.
- Inspect the actual waveform envelopes, listen to synchronized tracks, solo/mute, adjust gain, compare with the original, save a recombined WAV and download individual components.
- Record processing time, real-time factor, mixture reconstruction residual and export a JSON report.
- Genuine twelve-track DeFormer-S/M inference through the official command-line package when configured, with explicit device selection.
- Interactive GPU notebook exports a versioned, checksum-validated twelve-stem session ZIP. Import that ZIP into the local MacBook mixer without a cloud tunnel or API key.
- Verified checkpoint downloader using the official SHA-256 manifest. No checkpoints or upstream source files are bundled.
- Offline benchmark runner records per-stem SI-SDR, inference time, validates an entropy threshold and evaluates the selected threshold on held-out tracks.

**Status (v0.2):** The three-component DSP pipeline and HTTP upload/download are tested. Twelve-stem bundle export/import, checksums, path restrictions, alignment and API delivery are tested using deterministic synthetic fixtures and a mocked upstream executable. The real upstream DeFormer runtime, checkpoint download and inference have **not been run in this development environment**, which lacks PyTorch and a CUDA GPU. The notebook and local CPU path require a real hardware test. The frontend JavaScript passes syntax checks, but a browser playback test could not launch because this development host has no working Chromium binary. DSP components are **not** learned instrument stems. The adaptive hypothesis remains unvalidated.

## Run on your MacBook

Use Python 3.10–3.12 and FFmpeg, then from the project directory:

```bash
# macOS (if Homebrew is available)
brew install ffmpeg

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. Select an audio file you have permission to use, choose DSP baseline, and press Separate audio. Click Play after the results appear. On slower machines, begin with a 10–30 second clip. The browser loads all tracks into memory during playback, so shorter clips are also useful with the 12-stem mode.

No cloud API, key, pretrained model or GPU is required for the DSP baseline. FFmpeg and Python run locally. This is a single-user workbench, not a production internet service. Jobs are stored in the ignored `runs/` directory; a new session removes the prior session from the running server. After stopping the app you may manually delete the remaining `runs/` directory. Uploaded recordings are never committed to Git.

## Enable authentic twelve-stem inference

DeFormer is the upstream model by Or Tal and Yossi Adi. Its official S (46M parameters) and M (152.5M) checkpoints estimate all twelve instrument families: drums, bass, vocals, piano, acoustic guitar, electric guitar, wind, pitched percussion, keys, sitar, sound effects and strings. A recording need not contain all twelve; output for an absent instrument may contain silence or bleed. Neither twelve labels nor a matching reconstruction proves separation accuracy.

The [official code](https://github.com/facebookresearch/DeFormer) and [weights](https://huggingface.co/facebook/DeFormer) are licensed CC BY-NC 4.0: use them only for non-commercial research and education and attribute the authors. Audial does not redistribute the upstream code or checkpoint files.

### Option A — Google Colab GPU (recommended first test)

[Open the Audial 12-stem notebook in Google Colab](https://colab.research.google.com/github/Padam-13/Audial/blob/main/notebooks/Audial_12_Stem.ipynb).

From the updated Audial folder on your Mac:

```bash
git pull --ff-only
source .venv/bin/activate
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

1. Open the notebook link above. Select **Runtime → Change runtime type → GPU**.
2. Run each cell in sequence. The first cell checks the NVIDIA GPU and PyTorch/torchaudio environment; the setup installs the inspected upstream code revision without replacing Colab's matching Torch packages.
3. Use DeFormer-S for the first run. The notebook downloads the official checkpoint, checks its SHA-256, and uploads a single audio file you have permission to process. Start with a 10–20 second clip. The notebook limits recordings to 60 seconds/100 MB.
4. Run the actual separation cell, then download its `.audial.zip` session. It contains one original WAV, twelve aligned stem WAVs and a manifest. It contains no models or executables.
5. In local Audial at http://127.0.0.1:8000, select **Import GPU result · 12 stems**, choose the ZIP and click **Import twelve stems**. You can drag the ZIP into the dropzone as well.
6. Listen to each isolated stem, solo/mute, change gain, compare to the original and download WAV files or a mix.

The local app validates the archive's fixed member list, size limits, SHA-256, sample rate, frame counts and finite samples. Model metadata and inference time are marked **producer-reported** (checksums establish consistency, not the authenticity of a claimed model). Reconstruction residual is not a measure of stem accuracy.

Colab runs the inference interactively in the notebook. No public tunnel or unattended web service is created. Audio is explicitly uploaded by you to the notebook runtime; it is not automatically sent anywhere from the Audial app. Cloud GPU availability, CUDA/driver compatibility, BF16 support and runtime limits vary. If an inference cell fails, do not import a fake result; use a compatible GPU/runtime instead. The real model has not yet been tested on a Colab GPU by this project.

### T4 / low-VRAM GPUs

DeFormer uses native fixed-window attention, so even a very short input can require a large attention allocation. Audial's optional inference-only memory adapter bounds the estimated attention score matrix by slicing independent batches and queries while preserving **all keys and values**, and runs decoder fusion over independent slot/frequency rows. It does not alter the checkpoint or remove instrument slots. The Colab notebook enables it automatically on pre-Ampere GPUs or GPUs with under 24 GiB. Older GPUs can optionally try PyTorch's memory-efficient FP16 attention kernel (attention only); if unavailable or non-finite, the runner falls back to bounded original-dtype attention. FP16 changes numerical precision and the runner trades speed for memory; real hardware and separation-quality validation remain outstanding.

To update an already-open notebook without re-downloading checkpoints, run a new cell:

```python
import os, subprocess
subprocess.run(["git", "-C", str(AUDIAL), "pull", "--ff-only"], check=True)
os.environ["AUDIAL_LOW_VRAM"] = "1"
os.environ["AUDIAL_T4_FP16_ATTENTION"] = "1"  # optional; set 0 to preserve original attention dtype
os.environ["AUDIAL_ATTENTION_MB"] = "64"
os.environ["AUDIAL_VERBOSE"] = "1"
os.environ["AUDIAL_INFERENCE_TIMEOUT"] = "3600"
```

Rerun inference with the already-uploaded source. If VRAM is still insufficient, set `AUDIAL_ATTENTION_MB=32` for smaller score blocks (not a hard overall VRAM limit) or switch to compatible higher-memory hardware. More memory-efficient inference may take substantially longer; never create synthetic substitute stems.

### Option B — Direct inference on your Mac (experimental CPU)

The official package exposes a CPU inference option. Direct Mac CPU inference may be slow and is **not yet tested** by this project. Start with S and a very short clip. Do not assume MPS works.

```bash
# Run inside Audial's activated Python 3.12 environment
python -m pip install -r requirements-deformer.txt
python setup_deformer.py --models s
export DEFORMER_DEVICE=cpu
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The checkpoint downloader verifies the official published checksums and defaults to the ignored `models/` directory. When the executable and checkpoint exist, S becomes selectable; this configuration check is not a guarantee inference works on your hardware. If it errors or is too slow, use the notebook option. Optionally configure both checkpoints with `python setup_deformer.py --models both`; adaptive mode then becomes selectable. CPU timeout is 30 minutes per job.

### Option C — Direct interactive inference on a private NVIDIA GPU server

For a compatible GPU workstation or VM that you control, use the official pinned Pixi environment (the upstream release was evaluated with CUDA 13.2 on an H100):

```bash
# On the GPU host, after installing Pixi and a compatible NVIDIA driver:
git clone https://github.com/facebookresearch/DeFormer.git
cd DeFormer
git checkout 479901744958475bca09d0c1e52ae088752fb056
pixi install --frozen
pixi run setup
export DEFORMER_REPO="$PWD"
cd ..
git clone https://github.com/Padam-13/Audial.git
cd Audial
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt 'huggingface_hub>=0.24,<2'
python setup_deformer.py --models s
export DEFORMER_DEVICE=cuda
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

On your Mac in a separate terminal, forward the GPU host's private loopback port (replace the user and host with your actual authorized SSH account):

```bash
ssh -N -L 8000:127.0.0.1:8000 username@your-gpu-host
```

Open http://127.0.0.1:8000 and select S. The browser uploads directly to the remote Audial instance through your authenticated encrypted SSH connection. The GPU server runs the model and serves the mixer; no third-party upload or public unauthenticated endpoint is needed. Use a different local port if your local Audial instance is running, e.g. `-L 8001:127.0.0.1:8000`. Never bind this single-user app to a public interface. Cloud VM costs and setup are not included.

On a GPU host you can instead install the pinned `requirements-deformer.txt` into an environment with matching compatible PyTorch and torchaudio. The adapter uses the executable in its environment, or the upstream Pixi runner when `DEFORMER_REPO` is set to a valid checkout with Pixi. Explicit paths `DEFORMER_S_CKPT` and `DEFORMER_M_CKPT` override the default `models/` paths. `DEFORMER_DEVICE` accepts `cpu`, `cuda`, `cuda:N` or experimental `mps`; leaving it unset delegates device selection to the upstream CLI. It always requests batch size 1 and all twelve stems.

### Generate a session ZIP outside Colab

With the configured upstream executable and checkpoint:

```bash
python cloud_bundle.py /path/to/recording.wav --model deformer_s --output result.audial.zip
```

Adaptive and M are also supported. All twelve outputs must be present and aligned; errors never yield placeholder instrument tracks. The bundle does not contain raw datasets or audio until you explicitly run inference on your own file. Its size can be hundreds of MB for longer files.

## Architecture

```mermaid
flowchart TD
    N[Interactive GPU notebook] --> Z[Validated twelve-stem ZIP]
    Z --> H
    A[Local recording] --> B[FFmpeg decode and resample]
    B --> C[STFT spectral features]
    B --> D{Selected engine}
    C --> D
    D -->|CPU| E[HPSS masks and residual]
    D -->|GPU| F[Official DeFormer S or M]
    D -->|Adaptive| G[Entropy threshold]
    G --> F
    E --> H[Aligned component WAVs]
    F --> H
    H --> I[Web Audio synchronized mixer]
    H --> J[Inference metrics]
    I --> K[Export current mix]
```

### Signal processing

The mixed waveform is modeled as the sum of unknown sources. The DSP baseline uses an STFT with a 2,048-sample window and 512-sample hop. Median filtering in the time direction estimates sustained harmonic structures; median filtering in frequency estimates transient structures. The squared percussive magnitude relative to the sum of harmonic and percussive powers creates a soft mask. A smooth low-pass weighting partitions the nonpercussive portion below approximately 180 Hz. The remaining mixture is assigned to the tonal residual. Stereo-linked masks retain interchannel relationships and overlap-weighted chunking limits memory. This baseline cannot isolate a violin from a guitar at the same pitch.

## Research extension: adaptive inference routing

**Hypothesis:** A simple audio complexity feature may identify some recordings for which the smaller checkpoint gives comparable source quality at lower latency.

The application uses normalized spectral entropy as an explicitly experimental threshold. Its default threshold (0.58) is an unvalidated starting point, not a scientifically established value. Both S and M must be configured to enable routing. Override the threshold after validation:

```bash
export AUDIAL_ENTROPY_THRESHOLD=0.58
```

To evaluate the hypothesis, provide aligned, licensed WAV stem recordings with the following structure. Each folder contains the available *true* instrument-family signals; missing references are not scored. Keep validation/test artists and tracks disjoint. Do not include separated predictions as ground truth. The runner recombines the provided references into the evaluated mixture.

```
dataset/
  validation/
    song_001/
      drums.wav
      bass.wav
      vocals.wav
      e_guitar.wav
  test/
    song_002/
      drums.wav
      bass.wav
      piano.wav
      vocals.wav
```

```bash
python benchmark.py /path/to/dataset --tolerance-db 0.5 --output results
```

The script executes both pretrained models per recording, measures wall-clock inference (including model CLI startup), measures spectral feature processing for the adaptive policy, computes SI-SDR against the available non-silent references (a completely silent estimate of a non-silent reference is assigned a -80 dB floor), and chooses the fastest entropy threshold within 0.5 dB of the always-M validation score. It then reports held-out quality, total time, real-time factor and the S/M decision counts in JSON and CSV. These are track-level SI-SDR scores, **not** the paper's cSDR values. Compare on the same hardware, versions and input duration; M is not assumed always better.

This is a baseline experiment, not evidence that entropy predicts separation complexity. Expand to more features, repeat runs, report variance across tracks, compare other lightweight routing models and evaluate a larger public authorized multitrack dataset before claiming a research result.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
node --check static/app.js # optional
```

Tests use deterministic non-musical noise fixtures, not downloaded songs or real network inference. They check WAV round-trip, exact DSP mixture consistency, spectral features, SI-SDR, threshold selection, real FFmpeg upload/separation/download HTTP, twelve-stem archive round-trip and corruption rejection, imported timing provenance and the upstream CLI integration contract with a mocked executable. FFmpeg is required for the audio API/producer tests. The mock does not establish real model quality or GPU compatibility.

## Repository structure

- `engine.py` — DSP, features, optional neural adapter, SI-SDR
- `app.py` — local FastAPI job API
- `static/` — responsive multitrack browser UI
- `benchmark.py` — held-out model-routing experiment
- `cloud_bundle.py` — GPU inference CLI and validated portable session exchange
- `setup_deformer.py` — official checkpoint download and SHA-256 validation
- `low_vram.py` — optional inference-only bounded attention and decoder fusion, with numerical chunking tests
- `notebooks/Audial_12_Stem.ipynb` — interactive GPU workflow
- `requirements-deformer.txt` — optional upstream neural runtime pinned to inspected commit
- `tests/` — numerical, API, archive validation and mocked upstream inference tests

## Attribution

DeFormer is research by Or Tal and Yossi Adi. [Paper](https://arxiv.org/abs/2612.27220) · [Upstream code](https://github.com/facebookresearch/DeFormer) · [Checkpoint repository](https://huggingface.co/facebook/DeFormer). The upstream model/code is CC BY-NC 4.0; Audial does not redistribute any of it or claim authorship of the pretrained model. Audial is a separately implemented local research workbench.

Use only audio you own or have permission to process. No recording, dataset, or model is included in this repository.
