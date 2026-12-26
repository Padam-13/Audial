import io,time,unittest
import numpy as np
from scipy.io import wavfile
from fastapi.testclient import TestClient
from app import app
class TestApi(unittest.TestCase):
    def test_real_upload_and_download(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/").status_code,200)
            self.assertTrue(client.get("/api/config").json()["models"]["dsp"])
            audio=io.BytesIO()
            x=np.random.default_rng(43).normal(0,.03,(22050,2)).astype("float32")
            wavfile.write(audio,44100,x)
            response=client.post("/api/jobs?backend=dsp&filename=fixture.wav",content=audio.getvalue())
            self.assertEqual(response.status_code,202)
            j=response.json()["id"]
            try:
                for i in range(100):
                    result=client.get("/api/jobs/"+j).json()
                    if result["status"] in ("done","error"):break
                    time.sleep(.1)
                self.assertEqual(result["status"],"done",result)
                self.assertEqual(len(result["tracks"]),3)
                arrays=[]
                for track in result["tracks"]:
                    r=client.get(track["url"]);self.assertEqual(r.status_code,200)
                    sr,data=wavfile.read(io.BytesIO(r.content));self.assertEqual(sr,44100)
                    arrays.append(data)
                np.testing.assert_allclose(sum(arrays),x,atol=1e-7)
                self.assertLess(result["reconstruction_error_dbfs"],-100)
            finally:client.delete("/api/jobs/"+j)
    def test_bad_input(self):
        with TestClient(app) as client:
            self.assertEqual(client.post("/api/jobs?backend=missing",content=b"x").status_code,400)
            self.assertEqual(client.post("/api/jobs",content=b"").status_code,400)
if __name__=="__main__":unittest.main()
