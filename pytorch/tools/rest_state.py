"""Rest state (h*, c*) of the stage-1 LSTM for one checkpoint (stage1_rest_state: 300 iterations from the zero state
under the input beta), saved for the gate references and the runtime export (the same bits in both).
Run from the folder pytorch/: PYTHONPATH=. python tools/rest_state.py CKPT OUT_PT"""
import sys

import torch

sys.path.insert(0, '.')
from reference import build_model  # noqa: E402  (this folder is on the path when run as a script)
from models.detection.recurrent_backbone.maxvit_rnn import stage1_rest_state  # noqa: E402

ckpt, out = sys.argv[1:3]
torch.set_num_threads(2)
model = build_model(ckpt)
st1 = model.backbone.stages[0]
h, c, last = stage1_rest_state(st1)
beta = st1.downsample_cf2cl.norm.bias.detach().float().clone()
dist0 = float(h.abs().mean())
torch.save({'h_rest': h, 'c_rest': c, 'beta': beta, 'last_step': last, 'ckpt': ckpt, 'torch': torch.__version__}, out)
print(f'mean|h*| {dist0:.9f} (= distance of the zero state), mean|c*| {float(c.abs().mean()):.9f}, '
      f'max|h*| {float(h.abs().max()):.6f}, last step {last:.2e}, torch {torch.__version__}; saved {out}')
