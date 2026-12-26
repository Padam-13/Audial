"""Round-trip tests use deterministic noise slices as synthetic test fixtures, never actual neural predictions."""
import io
import json
import os
import subprocess
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
from fastapi.testclient import TestClient

import cloud_bundle
import engine
import setup_deformer
from app import app


class TestCloudBundle(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.x=np.random.default_rng(52).normal(0,.02,(22050,2)).astype("float32")
        self.mix=self.root/"mix.wav"
        engine.write_wav(self.mix,self.x)
        self.paths={}
        for n in engine.DEFORMER_NAMES:
            p=self.root/(n+".wav")
            engine.write_wav(p,self.x/12)
            self.paths[n]=p
        self.bundle=self.root/"fixture.audial.zip"
        cloud_bundle.write_bundle(self.bundle,self.mix,self.paths,backend="deformer_s",elapsed=2.4,
                                  filename="synthetic-fixture.wav",device="test-only")

    def tearDown(self):
        self.tmp.cleanup()

    def mutate(self, name, fn, extra=None):
        output=self.root/"bad.zip"
        with zipfile.ZipFile(self.bundle) as original, zipfile.ZipFile(output,"w") as changed:
            for i in original.infolist():
                raw=original.read(i)
                changed.writestr(i.filename,fn(raw) if i.filename==name else raw)
            if extra:
                changed.writestr(extra,b"unexpected")
        return output

    def test_round_trip(self):
        x,stems,meta=cloud_bundle.read_bundle(self.bundle,self.root/"parsed")
        self.assertEqual(tuple(stems),engine.DEFORMER_NAMES)
        self.assertEqual(meta["model"],"deformer_s")
        self.assertEqual(meta["inference_seconds"],2.4)
        np.testing.assert_array_equal(x,self.x)
        np.testing.assert_allclose(sum(stems.values()),self.x,atol=1e-7)

    def test_detects_changed_audio(self):
        f=self.mutate("drums.wav",lambda raw:raw[:-1]+bytes([raw[-1]^1]))
        with self.assertRaisesRegex(ValueError,"Checksum"):
            cloud_bundle.read_bundle(f,self.root/"parsed")

    def test_rejects_unexpected_member(self):
        f=self.mutate("manifest.json",lambda raw:raw,extra="../escape.wav")
        with self.assertRaisesRegex(ValueError,"exactly twelve"):
            cloud_bundle.read_bundle(f,self.root/"parsed")
        self.assertFalse((self.root/"escape.wav").exists())

    def test_rejects_wrong_frame_metadata(self):
        def wrong(raw):
            data=json.loads(raw);data["frames"]+=1
            return json.dumps(data).encode()
        f=self.mutate("manifest.json",wrong)
        with self.assertRaisesRegex(ValueError,"mismatched"):
            cloud_bundle.read_bundle(f,self.root/"parsed")

    def test_requires_neural_model_name(self):
        with self.assertRaisesRegex(ValueError,"twelve DeFormer"):
            cloud_bundle.write_bundle(self.root/"invalid.zip",self.mix,self.paths,backend="dsp",
                                      elapsed=1,filename="fixture.wav")

    def test_bundle_http_import_and_download(self):
        with TestClient(app) as client:
            config=client.get("/api/config").json()
            self.assertTrue(config["models"]["cloud_bundle"])
            self.assertEqual(config["bundle_max_seconds"],60)
            response=client.post("/api/jobs?backend=cloud_bundle&filename=test.zip",content=self.bundle.read_bytes())
            self.assertEqual(response.status_code,202)
            jid=response.json()["id"]
            try:
                for i in range(150):
                    result=client.get("/api/jobs/"+jid).json()
                    if result["status"] in ("done","error"):
                        break
                    time.sleep(.05)
                self.assertEqual(result["status"],"done",result)
                self.assertEqual(result["execution"],"imported_bundle")
                self.assertEqual(result["timing"],"producer_reported")
                self.assertEqual(result["backend"],"deformer_s")
                self.assertEqual(result["device"],"test-only")
                self.assertEqual(result["filename"],"synthetic-fixture.wav")
                self.assertEqual([t["name"] for t in result["tracks"]],list(engine.DEFORMER_NAMES))
                self.assertEqual(result["elapsed"],2.4)
                for track in result["tracks"]:
                    r=client.get(track["url"])
                    self.assertEqual(r.status_code,200)
                    sr,samples=wavfile.read(io.BytesIO(r.content))
                    self.assertEqual(sr,44100)
                    np.testing.assert_array_equal(samples,self.x/12)
                self.assertEqual(client.get(f"/api/jobs/{jid}/audio/manifest.json").status_code,404)
            finally:
                client.delete("/api/jobs/"+jid)

    def test_bundle_producer_invokes_actual_adapter_contract(self):
        # Substitute the upstream subprocess, not engine.separate. This exercises
        # CLI arguments, output discovery, length checks and the export contract.
        checkpoint=self.root/"deformer_s.pt"
        checkpoint.write_bytes(b"fixture only")
        def fake_cli(args,**kwargs):
            self.assertEqual(args[:2],["deformer-separate-fixture","--ckpt"])
            self.assertIn("--device",args)
            self.assertEqual(args[args.index("--device")+1],"cuda")
            self.assertEqual(args[args.index("--batch-size")+1],"1")
            output=Path(args[args.index("-o")+1])/"mix"
            output.mkdir(parents=True)
            for name in engine.DEFORMER_NAMES:
                engine.write_wav(output/(name+".wav"),self.x/12)
            return subprocess.CompletedProcess(args,0,stdout="",stderr="")
        # Preserve FFmpeg decode subprocess; patch only the fake upstream CLI call.
        real_run=subprocess.run
        def dispatch(args,**kwargs):
            return fake_cli(args,**kwargs) if args[0]=="deformer-separate-fixture" else real_run(args,**kwargs)
        out=self.root/"produced.zip"
        with patch.dict(os.environ,{"DEFORMER_S_CKPT":str(checkpoint),"DEFORMER_DEVICE":"cuda"}), \
             patch.object(engine,"model_runner",return_value=(["deformer-separate-fixture"],None)), \
             patch.object(engine.subprocess,"run",side_effect=dispatch):
            meta=cloud_bundle.separate_to_bundle(self.mix,out)
        self.assertEqual(meta["model"],"deformer_s")
        _,stems,_=cloud_bundle.read_bundle(out,self.root/"produced")
        self.assertEqual(tuple(stems),engine.DEFORMER_NAMES)

    def test_bad_checkpoint_checksum_parser(self):
        h="a"*64
        self.assertEqual(setup_deformer.checksums(h+"  ./deformer_s.pt\ninvalid"),{"deformer_s.pt":h})


if __name__=="__main__":
    unittest.main()
