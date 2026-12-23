"""Mean loss of a model of the library transformers on the texts of the statistics: hfloss.py MODEL TEXTS.npz ROWS"""
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ids = torch.as_tensor(np.load(sys.argv[2])['train'][-int(sys.argv[3]):, :1024]).long().cuda()
m = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
total = 0
with torch.no_grad():
    for a in range(0, len(ids), 8):
        x = ids[a:a + 8]
        p = m(x).logits.float().log_softmax(-1)
        total -= p.gather(2, torch.roll(x, -1, 1)[..., None]).sum().item()
print(f'{total / ids.numel():.4f}', m.config.rope_parameters)
