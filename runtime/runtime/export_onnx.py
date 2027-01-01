"""Export one configuration of RVT-T as a single-frame ONNX model with explicit recurrent state.

Usage (from the folder runtime/, the export environment with torch 2.6.0):
  PYTHONPATH=. python runtime/export_onnx.py VARIANT OUT_DIR --ckpt CKPT [--opset 17] [--exporter legacy|dynamo]
The example input is frame 2 of the quiet block in RVT_BLOCKS.
Writes OUT_DIR/VARIANT.onnx (inputs x, h1..c4; outputs det, h1_out..c4_out) and, for sparse variants,
OUT_DIR/VARIANT_debug.onnx with 8 more outputs kept_1..kept_8 (flat positions of the kept tokens of the 8
attention layers, in the order S1-W, S1-G, ..., S4-G), and OUT_DIR/VARIANT_export.json (status, warnings, ops).
"""
import argparse
import json
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from runtime.common import (build_model, select, set_export_friendly, set_export_direct, pairs_blocks, SingleFrame,
                            zero_states_torch, load_frames_torch, STATE_NAMES, OUT_NAMES)

from runtime.active_common import BLOCKS


class SingleFrameDebug(SingleFrame):
    def forward(self, x, h1, c1, h2, c2, h3, c3, h4, c4):
        outs = super().forward(x, h1, c1, h2, c2, h3, c3, h4, c4)
        _, blocks = pairs_blocks(self.model)
        return outs + tuple(b.last_kept for b in blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('variant')
    ap.add_argument('out_dir')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--exporter', default='legacy', choices=['legacy', 'dynamo'])
    ap.add_argument('--no-debug', action='store_true')
    ap.add_argument('--direct', action='store_true', help='gather the kept tokens straight from the image layout')
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model = build_model(a.ckpt)
    select(model, a.variant)
    set_export_friendly(model, True)
    set_export_direct(model, a.direct)
    frames = load_frames_torch(BLOCKS['quiet'], n=3)
    st = zero_states_torch()
    wrap = SingleFrame(model).eval()
    with torch.no_grad():
        for x in frames[:2]:
            st = list(wrap(x, *st)[1:])
    args = (frames[2],) + tuple(st)
    sparse = a.variant != 'dense'
    report = {'variant': a.variant, 'opset': a.opset, 'exporter': a.exporter, 'torch': torch.__version__,
              'direct_gather': a.direct}
    todo = [('', SingleFrame(model).eval(), OUT_NAMES)]
    if sparse and not a.no_debug:
        todo.append(('_debug', SingleFrameDebug(model).eval(), OUT_NAMES + [f'kept_{i + 1}' for i in range(8)]))
    for suffix, mod, out_names in todo:
        path = out_dir / f'{a.variant}{suffix}.onnx'
        t0 = time.time()
        rec = {}
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                if a.exporter == 'legacy':
                    from runtime.onnx_symbolics import register
                    register(a.opset)
                    torch.onnx.export(mod, args, str(path), input_names=['x'] + STATE_NAMES,
                                      output_names=out_names, opset_version=a.opset, do_constant_folding=True,
                                      dynamo=False)
                else:
                    prog = torch.onnx.export(mod, args, input_names=['x'] + STATE_NAMES, output_names=out_names,
                                             opset_version=a.opset, dynamo=True)
                    prog.save(str(path))
            rec['ok'] = True
            msgs = Counter()
            for x in w:
                msgs[f'{x.category.__name__}: {str(x.message).splitlines()[0][:160]} '
                     f'({Path(x.filename).name}:{x.lineno})'] += 1
            rec['warnings'] = {k: v for k, v in msgs.items()}
            import onnx
            m = onnx.load(str(path))
            rec['ops'] = dict(sorted(Counter(n.op_type for n in m.graph.node).items()))
            rec['outputs'] = [(o.name, [d.dim_value if d.HasField('dim_value') else d.dim_param
                                        for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]
            rec['size_MB'] = round(path.stat().st_size / 1e6, 2)
        except Exception as e:
            rec['ok'] = False
            rec['error'] = f'{type(e).__name__}: {str(e)[:2000]}'
            rec['traceback'] = traceback.format_exc()[-4000:]
        rec['seconds'] = round(time.time() - t0, 1)
        report['model' + suffix] = rec
        print(a.variant, suffix or '(timed)', 'ok' if rec['ok'] else 'FAILED', rec.get('error', ''), flush=True)
        if rec['ok']:
            print('  ops', rec['ops'])
            for k, v in rec['warnings'].items():
                print('  warn x%d' % v, k)
    # one-frame check in ONNX Runtime against the export-friendly PyTorch path
    if report['model']['ok']:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        sess = ort.InferenceSession(str(out_dir / f'{a.variant}.onnx'), so, providers=['CPUExecutionProvider'])
        feeds = {'x': args[0].numpy(), **{n: s.numpy() for n, s in zip(STATE_NAMES, st)}}
        res = sess.run(None, feeds)
        with torch.no_grad():
            ref = SingleFrame(model)(*args)
        report['one_frame_max_abs_diff'] = {n: float(np.abs(r - t.numpy()).max()) for n, r, t in
                                            zip(OUT_NAMES, res, ref)}
        print('  one frame vs PyTorch (export-friendly path):', report['one_frame_max_abs_diff'])
    (out_dir / f'{a.variant}_export.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
