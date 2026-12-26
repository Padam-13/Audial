import unittest
import numpy as np
from low_vram import attention_plan, bounded_attention


class TestBoundedAttention(unittest.TestCase):
    @staticmethod
    def dense(q,k,v,**kwargs):
        a=q@k.swapaxes(-1,-2)/np.sqrt(q.shape[-1])
        a-=a.max(axis=-1,keepdims=True)
        a=np.exp(a)
        return (a/a.sum(axis=-1,keepdims=True))@v

    def test_queries_keep_all_keys(self):
        rng=np.random.default_rng(17)
        q=rng.standard_normal((3,2,37,8),dtype=np.float32)
        k=rng.standard_normal((3,2,41,8),dtype=np.float32)
        v=rng.standard_normal((3,2,41,5),dtype=np.float32)
        calls=[]
        budget=8192
        def wrapped(a,b,c,**kwargs):
            self.assertEqual(b.shape[-2],41)
            self.assertEqual(c.shape[-2],41)
            calls.append(a.shape)
            self.assertLessEqual(a.shape[0]*a.shape[1]*a.shape[2]*b.shape[2]*4,budget)
            return self.dense(a,b,c)
        actual=bounded_attention(q,k,v,wrapped,budget,lambda block,shape:np.empty(shape,dtype=block.dtype))
        self.assertGreater(len(calls),1)
        np.testing.assert_allclose(actual,self.dense(q,k,v),rtol=1e-5,atol=1e-6)

    def test_large_t4_attention_plan(self):
        b,h,q,k=64,8,3072,3072
        budget=64*1024**2
        bs,qs=attention_plan(b,h,q,k,budget)
        self.assertLess(bs*qs,b*q)
        self.assertLessEqual(bs*h*qs*k*4,budget)


if __name__=="__main__":
    unittest.main()
