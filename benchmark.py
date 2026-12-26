"""Evaluate DeFormer S/M and fit a spectral-entropy router on validation only."""
import argparse, json, csv, tempfile, time
from pathlib import Path
import numpy as np
import engine

def evaluate(root):
    if not root.is_dir(): raise ValueError(f"Missing split {root}")
    records=[]
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        paths={name:folder/(name+".wav") for name in engine.DEFORMER_NAMES}
        paths={k:v for k,v in paths.items() if v.is_file()}
        if not paths: continue
        refs={}
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            for name,p in paths.items(): refs[name]=engine.decode(p,work/(name+".wav"))
            lengths={len(v) for v in refs.values()}
            if len(lengths)!=1: raise ValueError(f"Unaligned reference lengths: {folder}")
            mix=np.sum(list(refs.values()),axis=0,dtype=np.float32)
            source=work/"mixture.wav";engine.write_wav(source,mix)
            start=time.perf_counter(); features=engine.spectral_features(mix); feature_time=time.perf_counter()-start
            record={"song":folder.name,"duration_s":len(mix)/engine.SR,**features,"feature_seconds":feature_time}
            for key in ("s","m"):
                stems,_,seconds=engine.separate(source,mix,"deformer_"+key,work/key)
                scores={name:engine.si_sdr(ref,stems[name]) for name,ref in refs.items()}
                vals=[v for v in scores.values() if v is not None]
                if not vals: raise ValueError(f"No scorable stems for {folder}")
                record[key]={"seconds":seconds,"mean_si_sdr":float(np.mean(vals)),"per_stem":scores}
            records.append(record);print(folder.name,flush=True)
    if not records: raise ValueError(f"No stem folders in {root}")
    return records

def summary(records,mode,threshold=None):
    quality=[];times=[];counts={"s":0,"m":0}
    for r in records:
        chosen=mode if mode in ("s","m") else engine.choose_model(r,threshold)
        quality.append(r[chosen]["mean_si_sdr"]); counts[chosen]+=1
        times.append(r[chosen]["seconds"]+(r["feature_seconds"] if mode=="adaptive" else 0))
    return {"mean_track_si_sdr_db":float(np.mean(quality)),"total_seconds":float(sum(times)),
            "real_time_factor":float(sum(times)/sum(r["duration_s"] for r in records)),"choices":counts}

def fit(validation,tolerance):
    # Choose fastest router with quality within tolerance of always-M.
    target=summary(validation,"m")["mean_track_si_sdr_db"]-tolerance
    options=[(summary(validation,"adaptive",float(t)),float(t)) for t in np.linspace(0,1.001,101)]
    feasible=[(s,t) for s,t in options if s["mean_track_si_sdr_db"]>=target]
    return min(feasible,key=lambda st:st[0]["total_seconds"])[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path,help="Root with validation/ and test/ folders; aligned named stem WAVs")
    p.add_argument("--tolerance-db",type=float,default=.5)
    p.add_argument("--output",type=Path,default=Path("results"))
    args=p.parse_args()
    if not all(engine.model_available(k) for k in ("s","m")): p.error("Configure both checkpoints first.")
    if args.tolerance_db<0:p.error("Tolerance must be nonnegative.")
    val=evaluate(args.dataset/"validation")
    test=evaluate(args.dataset/"test")
    if {r["song"] for r in val}&{r["song"] for r in test}:raise ValueError("Validation and test song IDs overlap.")
    threshold=fit(val,args.tolerance_db)
    result={"threshold":threshold,"tolerance_db":args.tolerance_db,"metric":"Mean track-level SI-SDR; not paper cSDR",
            "validation":{k:summary(val,k,threshold) for k in ("s","m","adaptive")},
            "test":{k:summary(test,k,threshold) for k in ("s","m","adaptive")},
            "records":{"validation":val,"test":test}}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"benchmark.json").write_text(json.dumps(result,indent=2))
    with (args.output/"benchmark.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["split","song","entropy","model","seconds","mean_si_sdr_db"])
        for split,rows in result["records"].items():
            for r in rows:
                for k in ("s","m"):
                    w.writerow([split,r["song"],r["spectral_entropy"],k,r[k]["seconds"],r[k]["mean_si_sdr"]])
    print(json.dumps(result["test"],indent=2))
if __name__=="__main__":main()
