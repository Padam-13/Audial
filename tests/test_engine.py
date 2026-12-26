import unittest,tempfile
from pathlib import Path
import numpy as np
import engine, benchmark
class TestEngine(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(42).normal(0,.03,(22050,2)).astype(np.float32)
    def test_wav_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"test.wav";engine.write_wav(p,self.x)
            sr,y=engine.read_wav(p);self.assertEqual(sr,44100);np.testing.assert_array_equal(y,self.x)
    def test_mixture_consistent(self):
        result=engine.dsp_separate(self.x)
        self.assertEqual(tuple(result),engine.DSP_NAMES)
        for x in result.values():self.assertEqual(x.shape,self.x.shape);self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(sum(result.values()),self.x,atol=1e-7)
    def test_features(self):
        f=engine.spectral_features(self.x)
        self.assertTrue(0<=f["spectral_entropy"]<=1)
        self.assertTrue(f["centroid_hz"]>0)
        self.assertTrue(np.isfinite(list(f.values())).all())
    def test_si_sdr(self):
        self.assertGreater(engine.si_sdr(self.x,self.x*.5),60)
        self.assertIsNone(engine.si_sdr(np.zeros_like(self.x),self.x))
    def test_router(self):
        rows=[{"duration_s":1,"feature_seconds":.01,"spectral_entropy":.2,"s":{"seconds":1,"mean_si_sdr":10},"m":{"seconds":3,"mean_si_sdr":10}},
              {"duration_s":1,"feature_seconds":.01,"spectral_entropy":.8,"s":{"seconds":1,"mean_si_sdr":2},"m":{"seconds":3,"mean_si_sdr":9}}]
        threshold=benchmark.fit(rows,.5)
        self.assertEqual(benchmark.summary(rows,"adaptive",threshold)["choices"],{"s":1,"m":1})
if __name__=="__main__":unittest.main()
