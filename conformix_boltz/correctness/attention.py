"""
Test replacement of manual attention with F.scaled_dot_product_attention in 
AttentionPairBias changes math or gradients
"""

import torch
from boltz.model.layers.attention import AttentionPairBias
import time

torch.manual_seed(0)
layer = AttentionPairBias(c_s=32, c_z=8, num_heads=4).eval()

# Synthetic inputs: batch=2, 16 fake tokens
s = torch.randn(2, 16, 32, requires_grad=True)
z = torch.randn(1, 16, 16, 8)
mask = torch.ones(2, 16)

start_old = time.perf_counter()
out_old = layer.forward_old(s, z, mask, multiplicity=2)
grad_old = torch.autograd.grad(out_old.sum(), s)[0]
end_old = time.perf_counter()

start_new = time.perf_counter()
out_new = layer(s, z, mask, multiplicity=2)
grad_new = torch.autograd.grad(out_new.sum(), s)[0]
end_new = time.perf_counter()

assert torch.allclose(out_old, out_new, atol=1e-5)
assert torch.allclose(grad_old, grad_new, atol=1e-5)

print(f"Old: {end_old - start_old:.6f} seconds")
print(f"New: {end_new - start_new:.6f} seconds")