from __future__ import annotations
import threading, uuid, shutil, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import engine
import cloud_bundle

ROOT=Path(__file__).resolve().parent
JOBS=ROOT/"runs"
JOBS.mkdir(exist_ok=True)
MAX_BYTES=100*1024*1024
app=FastAPI(title="Audial",version="0.2.0")
jobs={}
lock=threading.Lock()
pool=ThreadPoolExecutor(max_workers=1)

def update(j,**kwargs):
    with lock: jobs[j].update(kwargs)

def worker(j,backend):
    directory=JOBS/j
    try:
        began=time.perf_counter()
        mix=directory/"mix.wav"
        imported=backend=="cloud_bundle"
        provenance={"execution":"local","timing":"measured"}
        if imported:
            update(j,status="processing",stage="Validating twelve-stem bundle",progress=.08)
            x,stems,meta=cloud_bundle.read_bundle(directory/"upload",directory/"model-output",
                lambda n:update(j,progress=.08+.65*n))
            chosen,elapsed=meta["model"],meta["inference_seconds"]
            engine.write_wav(mix,x)
            provenance={"execution":"imported_bundle","timing":"producer_reported",
                        "device":meta["device"],"upstream_revision":meta["upstream_revision"],
                        "low_memory_mode":meta["low_memory_mode"],
                        "requested_model":meta["requested_model"]}
            update(j,filename=meta["filename"],stage="Analyzing imported mix",progress=.78)
            features=engine.spectral_features(x)
        else:
            update(j,status="processing",stage="Decoding audio",progress=.08)
            x=engine.decode(directory/"upload",mix)
            update(j,stage="Analyzing spectrum",progress=.15)
            features=engine.spectral_features(x)
            update(j,stage="Separating sources",progress=.22)
            stems,chosen,elapsed=engine.separate(mix,x,backend,directory/"model-output",features,
                lambda n:update(j,progress=.22+.66*n))
            if chosen != "dsp":
                provenance["device"]=engine.inference_device() or "auto"
                provenance["low_memory_mode"]=engine.low_vram_enabled()
        update(j,stage="Preparing tracks",progress=.92)
        tracks=[]
        for name,a in stems.items():
            engine.write_wav(directory/(name+".wav"),a)
            tracks.append({"name":name,"peaks":engine.peaks(a),"rms_dbfs":engine.rms_db(a),"url":f"/api/jobs/{j}/audio/{name}.wav"})
        residual=x-sum(stems.values())
        update(j,status="done",stage="Ready",progress=1,backend=chosen,requested_backend=backend,
               duration=len(x)/engine.SR,sample_rate=engine.SR,features=features,elapsed=elapsed,
               real_time_factor=elapsed/(len(x)/engine.SR),reconstruction_error_dbfs=engine.rms_db(residual),
               **provenance,session_processing_seconds=time.perf_counter()-began,
               original={"peaks":engine.peaks(x),"url":f"/api/jobs/{j}/audio/mix.wav"},tracks=tracks)
    except Exception as e:
        update(j,status="error",stage="Failed",error=str(e)[:1200])
    finally:
        (directory/"upload").unlink(missing_ok=True)
        shutil.rmtree(directory/"model-output",ignore_errors=True)

@app.get("/api/config")
def config():
    s,m=engine.model_available("s"),engine.model_available("m")
    return {"models":{"dsp":True,"deformer_s":s,"deformer_m":m,"adaptive":s and m,"cloud_bundle":True},
            "max_seconds":engine.MAX_SECONDS,"max_mb":100,"sample_rate":engine.SR,
            "bundle_max_seconds":cloud_bundle.MAX_SECONDS,"bundle_max_bytes":cloud_bundle.MAX_BUNDLE_BYTES}

@app.post("/api/jobs",status_code=202)
async def create(request:Request,backend:str="dsp",filename:str="Recording"):
    cfg=config()
    if backend not in cfg["models"] or not cfg["models"][backend]:
        raise HTTPException(400,"Selected model is unavailable.")
    with lock:
        if any(v["status"] in ("queued","processing","uploading") for v in jobs.values()):
            raise HTTPException(409,"One job at a time. Wait for the current job to finish.")
        j=uuid.uuid4().hex
        jobs[j]={"id":j,"filename":Path(filename).name[:150],"status":"uploading","stage":"Uploading","progress":0}
    d=JOBS/j
    d.mkdir()
    n=0
    limit=cloud_bundle.MAX_BUNDLE_BYTES if backend=="cloud_bundle" else MAX_BYTES
    try:
        with (d/"upload").open("wb") as f:
            async for chunk in request.stream():
                n+=len(chunk)
                if n>limit: raise HTTPException(413,f"File is over {limit//(1024*1024)} MB.")
                f.write(chunk)
        if n==0: raise HTTPException(400,"Empty input file.")
    except BaseException:
        with lock: jobs.pop(j,None)
        shutil.rmtree(d,ignore_errors=True)
        raise
    update(j,status="queued",stage="Queued")
    pool.submit(worker,j,backend)
    return {"id":j}

@app.get("/api/jobs/{j}")
def status(j:str):
    with lock:
        if j not in jobs: raise HTTPException(404,"Unknown job.")
        return dict(jobs[j])

@app.get("/api/jobs/{j}/audio/{name}")
def audio(j:str,name:str):
    data=status(j)
    allowed={"mix.wav",*(t["name"]+".wav" for t in data.get("tracks",[]))}
    if data["status"]!="done" or name not in allowed:
        raise HTTPException(404,"Track unavailable.")
    return FileResponse(JOBS/j/name,media_type="audio/wav",filename=name)

@app.delete("/api/jobs/{j}")
def delete(j:str):
    data=status(j)
    if data["status"] not in ("done","error"):
        raise HTTPException(409,"Cannot delete an active job.")
    with lock: jobs.pop(j,None)
    shutil.rmtree(JOBS/j,ignore_errors=True)
    return {"deleted":True}

app.mount("/", StaticFiles(directory=ROOT/"static",html=True),name="ui")
