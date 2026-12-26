"""Inference-only memory adapter for the pinned official DeFormer package.

No weights, window size, labels or attention connectivity are altered.
Independent batch/frequency rows and (for unmasked attention) queries can be
processed in blocks while attending to the complete key/value sequence.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
import time


def attention_plan(batch, heads, queries, keys, budget_bytes):
    """Bound the *estimated float32 score matrix* per call, not total VRAM."""
    if min(batch, heads, queries, keys, budget_bytes) <= 0:
        raise ValueError("Attention dimensions and budget must be positive.")
    per_query = heads * keys * 4
    batch_step = max(1, min(batch, budget_bytes // (per_query * queries)))
    query_step = max(1, min(queries, budget_bytes // (per_query * batch_step)))
    return batch_step, query_step


def bounded_attention(q, k, v, attention, budget, allocate, **kwargs):
    """Split only independent batches and queries; never split/truncate keys."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]:
        raise ValueError("Low-memory attention expects matching [batch, head, sequence, channel] tensors.")
    bs, qs = attention_plan(q.shape[0], q.shape[1], q.shape[-2], k.shape[-2], budget)
    if bs == q.shape[0] and qs == q.shape[-2]:
        return attention(q, k, v, **kwargs)
    output = None
    for b in range(0, q.shape[0], bs):
        for j in range(0, q.shape[-2], qs):
            block = attention(q[b:b+bs, :, j:j+qs], k[b:b+bs], v[b:b+bs], **kwargs)
            if output is None:
                output = allocate(block, (*q.shape[:-1], v.shape[-1]))
            output[b:b+bs, :, j:j+qs] = block
    return output


def _enabled(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _budget():
    mb = int(os.environ.get("AUDIAL_ATTENTION_MB", "64"))
    if not 8 <= mb <= 512:
        raise ValueError("AUDIAL_ATTENTION_MB must be between 8 and 512.")
    return mb * 1024 * 1024


@contextmanager
def low_memory_inference():
    # Lazy dependencies: the ordinary DSP/import app does not require torch.
    import torch
    import torch.nn.functional as F
    from deformer.model.layers import ResidualAttention
    from deformer.model.blocks import JointFusionLayer
    from deformer.model import DeFormer

    budget = _budget()
    original_sdpa = F.scaled_dot_product_attention
    original_residual = ResidualAttention.forward
    original_fuse = JointFusionLayer._fuse
    original_model = DeFormer.forward
    fast = _enabled("AUDIAL_T4_FP16_ATTENTION")
    window = 0

    def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
                  *, scale=None, enable_gqa=False):
        nonlocal fast
        kwargs = dict(attn_mask=attn_mask, dropout_p=dropout_p,
                      is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
        # The pinned DeFormer uses ordinary, unmasked, dropout-free attention.
        # Splitting causal/masked queries would need different mask indexing.
        if attn_mask is not None or dropout_p != 0 or is_causal or enable_gqa or q.ndim != 4:
            raise RuntimeError("Low-memory adapter is restricted to unmasked, non-causal inference attention.")

        if fast and q.device.type == "cuda":
            # T4 has native FP16 support but not native BF16. Try the efficient
            # kernel only, never a huge automatic math fallback in this path.
            # Only attention's dtype changes; the upstream body stays unchanged.
            q16=k16=v16=result=None
            expected_dtype=torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else q.dtype
            try:
                from torch.nn.attention import SDPBackend, sdpa_kernel
                with torch.autocast("cuda", enabled=False), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    q16, k16, v16 = (t.to(torch.float16).contiguous() for t in (q,k,v))
                    if not all(bool(torch.isfinite(t).all().item()) for t in (q16,k16,v16)):
                        raise RuntimeError("FP16 attention conversion overflowed.")
                    result = original_sdpa(q16,k16,v16,**kwargs)
                    if not bool(torch.isfinite(result).all().item()):
                        raise RuntimeError("FP16 attention produced non-finite values.")
                    return result.to(expected_dtype)
            except (RuntimeError, ImportError) as error:
                fast = False
                # Leave the exception scope before allocating the fallback to
                # release references to the failed fused operation.
                print("Fused FP16 attention unavailable; using bounded original-dtype attention:", str(error)[:300], flush=True)
            q16=k16=v16=result=None
            if q.device.type == "cuda":
                torch.cuda.empty_cache()

        return bounded_attention(q,k,v,original_sdpa,budget,
                                 lambda block,shape:block.new_empty(shape),**kwargs)

    def residual(self, x):
        if self.training:
            raise RuntimeError("Low-memory DeFormer adapter is inference-only.")
        # Avoid building enormous full-batch Q/K/V tensors as well as scores.
        step = min(8, attention_plan(x.shape[0], self.attn.num_heads,
                   x.shape[1], x.shape[1], budget)[0])
        if step >= x.shape[0]:
            return original_residual(self,x)
        out = None
        for i in range(0,x.shape[0],step):
            y = original_residual(self,x[i:i+step])
            if out is None:
                out = y.new_empty(x.shape)
            out[i:i+step] = y
        return out

    def fusion(self, x, skip):
        if self.training:
            raise RuntimeError("Low-memory DeFormer adapter is inference-only.")
        # Upstream fusion attends along time independently for each frequency
        # row and decoder slot. Splitting these independent axes is equivalent.
        out = None
        for i in range(x.shape[0]):
            for f in range(0,x.shape[2],64):
                y = original_fuse(self,x[i:i+1,:,f:f+64,:],skip[i:i+1,:,f:f+64,:])
                if out is None:
                    out = y.new_empty(x.shape)
                out[i:i+1,:,f:f+64,:] = y
        return out

    def forward(self, *args, **kwargs):
        nonlocal window
        if self.training:
            raise RuntimeError("Low-memory DeFormer adapter is inference-only.")
        start = time.perf_counter()
        result = original_model(self,*args,**kwargs)
        window += 1
        print(f"Completed model window {window} ({time.perf_counter()-start:.1f} s)", flush=True)
        return result

    print(f"Audial low-memory attention enabled ({budget//1024**2} MiB score-block estimate; "
          f"optional fused FP16={fast}).", flush=True)
    F.scaled_dot_product_attention = attention
    ResidualAttention.forward = residual
    JointFusionLayer._fuse = fusion
    DeFormer.forward = forward
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original_sdpa
        ResidualAttention.forward = original_residual
        JointFusionLayer._fuse = original_fuse
        DeFormer.forward = original_model


def main():
    from deformer.cli import main as upstream_cli
    with low_memory_inference():
        upstream_cli()


if __name__ == "__main__":
    main()
