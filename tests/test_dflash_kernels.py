"""Training kernel checks, including the real head vocab size and GQA."""
import unittest

import torch
import torch.nn.functional as F

from qwen_adapter.dflash_kernels import sparse_mask, attention, fused_head_gradient
from qwen_adapter.dflash_training import visibility, head_gradient


class MaskTest(unittest.TestCase):
    def test_full_and_partial_tiles(self):
        for length in (128, 512, 3072):
            a = torch.linspace(0, length-16, 64).long()
            m = sparse_mask(a, length)
            ref = visibility(a, length, 16)[0, 0]
            idx = torch.arange(1024)
            token = m.mask_mod(None, None, idx[:, None], torch.arange(length + 1024))
            full = ref.reshape(8,128,-1,128).all(3).all(1)
            partial = ref.reshape(8,128,-1,128).any(3).any(1) & ~full
            for i in range(8):
                for mask, counts, ids in [(full,m.full_kv_num_blocks,m.full_kv_indices),
                                           (partial,m.kv_num_blocks,m.kv_indices)]:
                    self.assertEqual(mask[i].nonzero().flatten().tolist(),
                                     ids[0,0,i,:counts[0,0,i]].tolist())
            torch.testing.assert_close(ref,token)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class CudaTest(unittest.TestCase):
    def test_ce(self):
        torch.manual_seed(2)
        for size in (5001,151936):
            head = torch.randn(size,128,device='cuda',dtype=torch.float16) * .25
            head[0] = head[-1] = 1.
            h = torch.randn(3,15,128,device='cuda',dtype=torch.bfloat16)
            h[:,0] = 1.
            y = torch.randint(0,size,(3,15),device='cuda')
            y[:,0] = torch.tensor([0,size-1,0],device='cuda')
            args = h,head,y,torch.tensor([1,2,3],device='cuda'),7.,12
            expected, ref = head_gradient(*args,chunk=13)
            actual, got = fused_head_gradient(*args,chunk=31)
            print('CE',size,ref.tolist(),got.tolist(),flush=True)
            torch.testing.assert_close(ref,got,rtol=2.e-6,atol=1.e-6)
            self.assertLess((expected-actual).float().norm()/expected.float().norm(),.002)

    def test_gqa(self):
        torch.manual_seed(66)
        for n in (512,384,896,3072):
            a = torch.linspace(4,n-16,64,device='cuda').long()
            def tensor(h, length):
                return torch.randn(1,h,length,128,device='cuda',dtype=torch.bfloat16,requires_grad=True)
            q,k,v = tensor(32,1024),tensor(8,n+1024),tensor(8,n+1024)
            ref = F.scaled_dot_product_attention(q,k.repeat_interleave(4,1),
                                                  v.repeat_interleave(4,1),attn_mask=visibility(a,n,16))
            actual = attention(q,k,v,sparse_mask(a,n))
            upstream = torch.randn_like(q)
            expected = torch.autograd.grad(ref,(q,k,v),upstream)
            got = torch.autograd.grad(actual,(q,k,v),upstream)
            errors = [float((x-y).detach().float().norm()/x.detach().float().norm())
                      for x,y in zip((ref,*expected),(actual,*got))]
            print('GQA relative errors',n,errors,flush=True)
            self.assertLess(max(errors),.02)
            second = attention(q,k,v,sparse_mask(a,n))
            isolated, = torch.autograd.grad(second[:,:,:16].sum(),(v,))
            self.assertEqual(isolated[:,:,4:n].abs().max(),0.)
            self.assertEqual(isolated[:,:,n+16:].abs().max(),0.)


class InputTest(unittest.TestCase):
    def test_repeated_anchors_and_tail_batch(self):
        from qwen_adapter.dflash_pipeline import prepared_batches
        def row(i):
            return list(range(20+i*80)), 4
        groups = [[0,1,2,3],[6,5]]
        def compare(device):
            base = list(prepared_batches(row,groups,42,64,0))
            batches = list(prepared_batches(row,iter(groups),42,64,2,device))
            self.assertEqual([len(batch) for batch in batches],[4,2])
            for a, b in zip(base, batches, strict=True):
                for x,y in zip(a,b,strict=True):
                    for before,after in zip(x,y,strict=True):
                        torch.testing.assert_close(before,after.cpu())
        compare(None)
        if torch.cuda.is_available():
            compare(torch.device('cuda:0'))
