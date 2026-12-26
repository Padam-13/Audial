"""Audial's original DSP pipeline and optional official DeFormer CLI adapter."""
from __future__ import annotations
import os, shutil, subprocess, time, sys, re
from pathlib import Path
import numpy as np
from scipy import signal, ndimage
from scipy.io import wavfile

SR = 44100
MAX_SECONDS = 180
DSP_NAMES = ("low_band", "transients", "tonal")
DEFORMER_NAMES = ("drums","bass","vocals","piano","ac_guitar","e_guitar","wind","pitched_perc","keys","sitar","sfx","strings")

def read_wav(path):
    sr, data = wavfile.read(path)
    if data.dtype.kind == "u":
        midpoint = (np.iinfo(data.dtype).max + 1) / 2
        data = (data.astype(np.float32) - midpoint) / midpoint
    elif data.dtype.kind == "i":
        data = data.astype(np.float32) / max(abs(np.iinfo(data.dtype).min), np.iinfo(data.dtype).max)
    else:
        data = data.astype(np.float32)
    if data.ndim == 1:
        data = np.repeat(data[:,None], 2, axis=1)
    if data.shape[1] != 2:
        raise ValueError("Expected stereo or mono audio.")
    if not np.isfinite(data).all():
        raise ValueError("Audio contains non-finite samples.")
    return int(sr), data

def write_wav(path, data, sr=SR):
    wavfile.write(str(path), sr, np.asarray(data, dtype=np.float32))

def decode(source, destination):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg not found. Install it first.")
    command = ["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-y","-i",str(source),
               "-vn","-ac","2","-ar",str(SR),"-t",str(MAX_SECONDS+1),"-c:a","pcm_f32le",str(destination)]
    p = subprocess.run(command, capture_output=True, timeout=180)
    if p.returncode:
        raise ValueError("Could not decode audio. Check that this is a supported audio file.")
    sr, x = read_wav(destination)
    if len(x) < sr//4 or len(x) > sr*MAX_SECONDS:
        raise ValueError(f"Recording must be 0.25–{MAX_SECONDS} seconds long.")
    return x

def spectral_features(x, sr=SR):
    # Sample up to 30 seconds in evenly spaced windows across the recording.
    snippets = [x[i:i+min(sr*3,len(x))] for i in np.linspace(0,max(0,len(x)-sr*3),min(10,max(1,len(x)//(sr*3))),dtype=int)]
    entropies, centroids, fluxes = [], [], []
    for part in snippets:
        nfft = min(2048,len(part))
        f, _, z = signal.stft(part, fs=sr, nperseg=nfft, noverlap=nfft//2, axis=0)
        power = np.sum(np.abs(z)**2, axis=1)
        total = power.sum(axis=0)
        mask = total > 1e-12
        if not mask.any():
            continue
        p = power[:,mask] / total[mask][None,:]
        entropies.extend((-np.sum(p*np.log(p+1e-12),axis=0)/np.log(len(f))).tolist())
        centroids.extend((f@p).tolist())
        if p.shape[1]>1:
            fluxes.extend(np.sqrt(np.sum(np.diff(p,axis=1)**2,axis=0)).tolist())
    rms = float(np.sqrt(np.mean(x.astype(np.float64)**2)))
    return {"spectral_entropy": float(np.mean(entropies)) if entropies else 0.,
            "centroid_hz": float(np.mean(centroids)) if centroids else 0.,
            "spectral_flux": float(np.mean(fluxes)) if fluxes else 0.,
            "rms_dbfs": float(20*np.log10(max(rms,1e-12)))}

def _split_block(x, sr):
    # Stereo-linked masks derived from shared magnitude. HPSS uses median
    # filtering along time (stable harmonics) and frequency (broadband attacks).
    nfft=2048
    f, _, z=signal.stft(x, fs=sr, nperseg=nfft, noverlap=1536, axis=0)
    mag=np.sqrt(np.sum(np.abs(z)**2,axis=1))
    h=ndimage.median_filter(mag,size=(1,17),mode="nearest")
    p=ndimage.median_filter(mag,size=(17,1),mode="nearest")
    pm=p*p/(p*p+h*h+1e-12)
    low=1/(1+(f/180.)**6)
    low_mask=low[:,None]*(1-pm)
    out=[]
    for mask in (low_mask,pm):
        _, y=signal.istft(z*mask[:,None,:],fs=sr,nperseg=nfft,noverlap=1536,time_axis=-1,freq_axis=0)
        out.append(np.asarray(y.T[:len(x)],np.float32))
    return out

def dsp_separate(x,sr=SR,progress=lambda v: None):
    low=np.zeros_like(x); trans=np.zeros_like(x); weights=np.zeros(len(x),np.float32)
    block=sr*8; overlap=sr//2; hop=block-overlap
    starts=list(range(0,len(x),hop))
    for i,start in enumerate(starts):
        end=min(start+block,len(x))
        if end-start < 2048:
            # A negligible final tail is assigned via exact residual below.
            continue
        a,b=_split_block(x[start:end],sr)
        w=np.ones(end-start,np.float32)
        n=min(overlap,len(w))
        if start: w[:n]=np.linspace(0,1,n,dtype=np.float32)
        if end<len(x): w[-n:]=np.minimum(w[-n:],np.linspace(1,0,n,dtype=np.float32))
        low[start:end]+=a*w[:,None]
        trans[start:end]+=b*w[:,None]
        weights[start:end]+=w
        progress((i+1)/len(starts))
    low/=np.maximum(weights[:,None],1e-8)
    trans/=np.maximum(weights[:,None],1e-8)
    return {"low_band":low,"transients":trans,"tonal":x-low-trans}

def model_config(key):
    repo=os.environ.get("DEFORMER_REPO","")
    default=Path(__file__).resolve().parent/"models"/("deformer_"+key+".pt")
    ckpt=os.environ.get("DEFORMER_"+key.upper()+"_CKPT",str(default))
    return repo,ckpt

def low_vram_enabled():
    return os.environ.get("AUDIAL_LOW_VRAM","").strip().lower() in ("1","true","yes")


def model_runner():
    """Use the upstream executable installed in this environment, or a pinned Pixi checkout."""
    repo = os.environ.get("DEFORMER_REPO", "")
    adapter = str(Path(__file__).resolve().parent / "low_vram.py")
    if repo and Path(repo).is_dir() and shutil.which("pixi"):
        return (["pixi","run","python",adapter] if low_vram_enabled() else ["pixi","run","separate"]), repo
    executable = Path(sys.executable).parent / "deformer-separate"
    command = str(executable) if executable.is_file() and os.access(executable, os.X_OK) else shutil.which("deformer-separate")
    if not command: return None, None
    return ([sys.executable,adapter] if low_vram_enabled() else [command]), None

def model_available(key):
    _,ckpt=model_config(key)
    command,_=model_runner()
    return bool(ckpt and Path(ckpt).is_file() and command)

def inference_device():
    device=os.environ.get("DEFORMER_DEVICE", "").strip().lower()
    if device and not re.fullmatch(r"cpu|mps|cuda(?::[0-9]+)?",device):
        raise ValueError("DEFORMER_DEVICE must be cpu, mps, cuda or cuda:N.")
    return device or None

def choose_model(features, threshold=.58):
    """Unvalidated, configurable heuristic. Benchmark on validation data first."""
    return "m" if features["spectral_entropy"]>=threshold else "s"

def deformer_separate(path, output, key, progress=lambda v: None):
    if not model_available(key):
        raise RuntimeError(f"DeFormer-{key.upper()} not configured. See README for setup.")
    repo, ckpt=model_config(key)
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    command,cwd=model_runner()
    args=[*command,"--ckpt",str(Path(ckpt).resolve()),str(Path(path).resolve()),"-o",str(output),"--batch-size","1"]
    device=inference_device()
    if device: args.extend(["--device",device])
    verbose=os.environ.get("AUDIAL_VERBOSE","").strip().lower() in ("1","true","yes")
    timeout=int(os.environ.get("AUDIAL_INFERENCE_TIMEOUT","1800"))
    if not 1<=timeout<=7200: raise ValueError("Inference timeout must be between 1 and 7200 seconds.")
    try:
        p=subprocess.run(args,cwd=cwd,capture_output=not verbose,text=True,timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"DeFormer exceeded the {timeout//60}-minute inference limit. Try a shorter clip or a compatible GPU.") from e
    if p.returncode:
        raise RuntimeError("DeFormer failed: "+(p.stderr or p.stdout or "See streamed model output above.")[-6000:])
    files={}
    for name in DEFORMER_NAMES:
        matches=list(output.rglob(name+".wav"))
        if len(matches)!=1:
            raise RuntimeError(f"Expected exactly one {name}.wav in DeFormer output.")
        sr,x=read_wav(matches[0])
        if sr!=SR:
            from math import gcd
            g=gcd(sr,SR)
            x=signal.resample_poly(x,SR//g,sr//g,axis=0)
        files[name]=x.astype(np.float32)
    progress(1.)
    return files

def separate(path, x, backend, output, features=None, progress=lambda v:None, threshold=None):
    if threshold is None: threshold=float(os.environ.get("AUDIAL_ENTROPY_THRESHOLD",".58"))
    if not 0<=threshold<=1.001: raise ValueError("Invalid entropy threshold.")
    chosen=backend
    if backend=="adaptive": chosen="deformer_"+choose_model(features or spectral_features(x),threshold)
    start=time.perf_counter()
    if chosen=="dsp":
        stems=dsp_separate(x,progress=progress)
    elif chosen in ("deformer_s","deformer_m"):
        stems=deformer_separate(path,output,chosen[-1],progress)
        if any(abs(len(v)-len(x))>SR//20 for v in stems.values()):
            raise RuntimeError("DeFormer returned misaligned audio (over 50 ms duration difference).")
        # Correct small resampling-rounding differences, not missing or badly shortened tracks.
        stems={k:np.pad(v[:len(x)],((0,max(0,len(x)-len(v))),(0,0))) for k,v in stems.items()}
    else:
        raise ValueError("Unknown backend")
    return stems,chosen,time.perf_counter()-start

def rms_db(x):
    return float(20*np.log10(max(float(np.sqrt(np.mean(x.astype(np.float64)**2))),1e-12)))

def peaks(x,count=260):
    edges=np.linspace(0,len(x),count+1,dtype=int)
    return [round(float(np.max(np.abs(x[a:b]))),5) if b>a else 0. for a,b in zip(edges[:-1],edges[1:])]

def si_sdr(ref,est):
    """Scale-invariant SDR; undefined for silent references."""
    r=np.array(ref,dtype=np.float64,copy=True).ravel()
    e=np.array(est,dtype=np.float64,copy=True).ravel()
    r-=r.mean(); e-=e.mean()
    energy=np.dot(r,r)
    if energy<1e-10: return None
    if np.dot(e,e)<1e-10: return -80.0 # explicit floor for missing non-silent estimates
    target=np.dot(e,r)/energy*r
    return float(10*np.log10((np.dot(target,target)+1e-12)/(np.dot(e-target,e-target)+1e-12)))
