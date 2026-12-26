# Audial — Audio Source Separation Lab

Audial is a local, research-oriented audio workbench inspired by **DeFormer: Latent-Based Music Source Separation Beyond Four Stems** (Tal & Adi, 2026). It combines an original classical signal-processing implementation, a multitrack audio interface, optional pretrained neural inference, and a reproducible adaptive-routing experiment.

## What works

- Import local WAV, MP3, FLAC, M4A and other FFmpeg-supported recordings (maximum 180 seconds and 100 MB).
- Decode to stereo PCM at 44.1 kHz; compute normalized spectral entropy, centroid, spectral flux and RMS.
- CPU DSP baseline: stereo-linked time–frequency soft masks, harmonic/percussive median filters, low-frequency partition and exact residual reconstruction.
- Inspect the actual waveform envelopes, listen to synchronized tracks, solo/mute, adjust gain, compare with the original, save a recombined WAV and download individual components.
- Record processing time, real-time factor, mixture reconstruction residual and export a JSON report.
- Optional DeFormer-S/M adapter invokes the upstream official CLI when configured. No checkpoints or upstream source files are bundled.
- Offline benchmark runner records per-stem SI-SDR, inference time, validates an entropy threshold and evaluates the selected threshold on held-out tracks.

**Status:** The CPU pipeline and HTTP upload/download passed seven automated tests. The 12-stem adapter and benchmark workflow require external model weights and a supported GPU runtime; they have not yet been tested against actual DeFormer weights. The web audio interface has been syntax checked, but not yet browser-tested. DSP components are **not** learned instrument stems. The adaptive hypothesis remains unvalidated.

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

No cloud API, key, pretrained model or GPU is required for the DSP baseline. FFmpeg and Python run locally. This is a single-user local workbench, not a production internet service. Jobs are stored in the ignored `runs/` directory; a new session removes the prior session from the running server. After stopping the app you may manually delete the remaining `runs/` directory. Uploaded recordings are never committed to Git.

## Enable authentic twelve-stem inference

Use an NVIDIA GPU Linux machine with the environment supported by upstream DeFormer. The official release used a CUDA-enabled H100 environment; MacBook CPU/MPS compatibility is not established. Do not assume the upstream Pixi lockfile works on macOS. The app can run alongside the official GPU environment on the same host.

1. Install [Pixi](https://pixi.sh/) and follow the [official DeFormer setup instructions](https://github.com/facebookresearch/DeFormer).
2. Clone and configure it separately from Audial:

```bash
git clone https://github.com/facebookresearch/DeFormer.git
cd DeFormer
pixi install
pixi run setup
```

3. Download the official checkpoint(s) from [Hugging Face](https://huggingface.co/facebook/DeFormer). Review the CC BY-NC 4.0 license; use for non-commercial research/portfolio purposes only and attribute the original authors. Only download trusted checkpoints. Do not add them to Git.
4. From Audial's project directory, configure absolute paths and run the app:

```bash
export DEFORMER_REPO="/absolute/path/to/DeFormer"
export DEFORMER_S_CKPT="/absolute/path/to/deformer_s.pt"
export DEFORMER_M_CKPT="/absolute/path/to/deformer_m.pt" # optional
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The adapter follows the upstream CLI `pixi run separate --ckpt <checkpoint> <mixture.wav> -o <output>` and expects one file per named instrument family (drums, bass, vocals, piano, acoustic guitar, electric guitar, wind, pitched percussion, keys, sitar, sound effects and strings). The UI enables a model only if the required local paths and Pixi executable exist; this is a configuration check, not proof of GPU compatibility. Errors appear in the interface. For remote GPU access, use an SSH port-forward to port 8000 rather than exposing the unauthenticated app externally.

## Architecture

```mermaid
flowchart TD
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

Tests use deterministic non-musical noise fixtures, not downloaded songs. They check WAV round-trip, exact DSP mixture consistency, spectral features, SI-SDR, threshold selection and a real FFmpeg upload/separation/download HTTP round-trip. The last test requires FFmpeg.

## Repository structure

- `engine.py` — DSP, features, optional neural adapter, SI-SDR
- `app.py` — local FastAPI job API
- `static/` — responsive multitrack browser UI
- `benchmark.py` — held-out model-routing experiment
- `tests/` — numerical and API integration tests

## Attribution

DeFormer is research by Or Tal and Yossi Adi. [Paper](https://arxiv.org/abs/2612.27220) · [Upstream code](https://github.com/facebookresearch/DeFormer) · [Checkpoint repository](https://huggingface.co/facebook/DeFormer). The upstream model/code is CC BY-NC 4.0; Audial does not redistribute any of it or claim authorship of the pretrained model. Audial is a separately implemented local research workbench.

Use only audio you own or have permission to process. No recording, dataset, or model is included in this repository.
