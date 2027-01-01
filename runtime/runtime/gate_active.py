"""Correctness gate of the act_* models in ONNX Runtime with the custom operators, against a plain PyTorch
reference of the same rule. Also the helpers detections() and dets_compare() of the other gate scripts.

Both engines run their own recurrence over the 128 frames of a block (zero state at frame 0, state carried).
Per frame:
  - kept tokens: the 4 stage masks of the operator rvt.ActiveMasks (debug model) against the masks that the 8
    attention layers of the reference received (each layer must get the mask of its stage), and the statistics of
    every block of the runtime (kept tokens, sum of K_p^2, largest K_p, partitions with K_p > 0) against the same
    numbers computed from the reference layer mask and its partition layout;
  - the detector output (max abs difference; box coordinates are in pixels), the states at frames 0, 32, 64, 96, 127;
  - detections after the confidence filter (0.1) and NMS (0.45) of the validation; "identical" = same number, same
    classes, boxes within 0.01 px, scores within 1e-4 .
Usage: PYTHONPATH=. python runtime/gate_active.py NAME MODEL_DIR REF_NPZ BLOCK OUT_JSON [--lib L] [--threads 2]
NAME = act_* (MODEL_DIR/NAME.onnx and NAME_debug.onnx) or dense (MODEL_DIR/dense.onnx, no debug model).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from runtime.active_common import load_block, BLOCKS, stats_np, LAYERS
from runtime.common import STATE_NAMES, zero_states_np
from runtime.export_active import ort_session
from models.detection.yolox.utils.boxes import postprocess

HW = [(64, 80), (64, 80), (32, 40), (32, 40), (16, 20), (16, 20), (8, 10), (8, 10)]


def detections(det):
    out = postprocess(torch.from_numpy(det.copy()), num_classes=2, conf_thre=0.1, nms_thre=0.45)[0]
    return np.zeros((0, 7), np.float32) if out is None else out.numpy()


def dets_compare(dr, do):
    row = {'n_det': [len(dr), len(do)]}
    if len(dr) == len(do) and len(dr):
        # same order? match greedily by class and box (the NMS output is sorted by score)
        same_cls = bool(np.array_equal(dr[:, 6], do[:, 6]))
        box = float(np.abs(dr[:, :4] - do[:, :4]).max())
        score = float(np.abs(dr[:, 4] * dr[:, 5] - do[:, 4] * do[:, 5]).max())
        row.update(same_cls=same_cls, box_max_diff=box, score_max_diff=score,
                   identical=bool(same_cls and box < 0.01 and score < 1e-4))
    else:
        row['identical'] = len(dr) == len(do)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('model_dir')
    ap.add_argument('ref_npz')
    ap.add_argument('block', choices=list(BLOCKS))
    ap.add_argument('out_json')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--frames', type=int, default=128)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    md = Path(a.model_dir)
    dense = a.name == 'dense'
    sess = ort_session(md / f'{a.name}.onnx', a.threads)
    dbg = None if dense else ort_session(md / f'{a.name}_debug.onnx', a.threads)
    ref = np.load(a.ref_npz)
    frames = load_block(BLOCKS[a.block], n=a.frames)
    st, sd = zero_states_np(), zero_states_np()
    rows = []
    t0 = time.time()
    for i, x in enumerate(frames):
        o = sess.run(None, {'x': x, **dict(zip(STATE_NAMES, st))})
        st = o[1:9]
        rdet = ref[f'det_{i}']
        row = {'frame': i, 'det': float(np.abs(o[0] - rdet).max())}
        if f'h1_{i}' in ref.files:
            row['states'] = max(float(np.abs(o[1 + 2 * j] - ref[f'h{j + 1}_{i}']).max()) for j in range(4))
            row['states'] = max(row['states'], max(float(np.abs(o[2 + 2 * j] - ref[f'c{j + 1}_{i}']).max())
                                                   for j in range(4)))
        row.update(dets_compare(detections(rdet), detections(o[0])))
        if not dense:
            d = dbg.run(None, {'x': x, **dict(zip(STATE_NAMES, sd))})
            sd = d[1:9]
            row['debug_vs_timed'] = float(max(np.abs(p - q).max() for p, q in zip(o[:9], d[:9])))
            masks = [m.astype(bool) for m in d[9:13]]
            stats = d[13:21]
            if 'layer_0_0' in ref.files:
                lm = [np.unpackbits(ref[f'layer_{i}_{j}'])[:HW[j][0] * HW[j][1]].astype(bool).reshape(1, *HW[j])
                      for j in range(8)]
                sm = [ref[f'stage_{i}_{s}'] for s in range(4)]
            elif 'stage_0_0' in ref.files:
                # reference with the stage activity maps of the rule; the
                # window and the grid layer of a stage use the map of their stage
                sm = [ref[f'stage_{i}_{s}'] for s in range(4)]
                lm = [sm[j // 2] for j in range(8)]
            else:
                # dense reference (no selection) for the control model with every token active: all tokens kept
                assert a.name.endswith('_all'), 'a dense reference has no masks: only for the *_all control models'
                lm = [np.ones((1, *HW[j]), dtype=bool) for j in range(8)]
                sm = [lm[2 * s] for s in range(4)]
            row['stage_masks_equal'] = [bool(np.array_equal(masks[s], sm[s])) for s in range(4)]
            row['layer_kept_equal'] = [bool(np.array_equal(masks[j // 2], lm[j])) for j in range(8)]
            row['layer_kept_n'] = [int(m.sum()) for m in lm]
            row['stats_equal'] = [bool(np.array_equal(stats[j], stats_np(lm[j], window=j % 2 == 0)))
                                  for j in range(8)]
            row['stats'] = [stats[j].tolist() for j in range(8)]
        rows.append(row)
        if i % 32 == 31:
            print(a.name, a.block, 'frame', i + 1, f'{time.time() - t0:.0f} s', flush=True)
    s = {'frames': len(rows), 'det_max_abs_diff': max(r['det'] for r in rows),
         'states_max_abs_diff_at_checked_frames': max((r['states'] for r in rows if 'states' in r), default=None),
         'frames_dets_identical': sum(r['identical'] for r in rows),
         'frames_same_n_det': sum(r['n_det'][0] == r['n_det'][1] for r in rows),
         'detections_ref_runtime': [sum(r['n_det'][0] for r in rows), sum(r['n_det'][1] for r in rows)],
         'box_max_diff': max((r.get('box_max_diff', 0.0) for r in rows), default=0.0),
         'score_max_diff': max((r.get('score_max_diff', 0.0) for r in rows), default=0.0)}
    if not dense:
        s['frames_all_stage_masks_equal'] = sum(all(r['stage_masks_equal']) for r in rows)
        s['frames_all_layers_kept_equal'] = sum(all(r['layer_kept_equal']) for r in rows)
        s['frames_all_stats_equal'] = sum(all(r['stats_equal']) for r in rows)
        s['debug_vs_timed_max_abs_diff'] = max(r['debug_vs_timed'] for r in rows)
        kn = np.array([r['layer_kept_n'] for r in rows], dtype=float)
        tot = np.array([h * w for h, w in HW], dtype=float)
        s['kept_share_mean_per_layer_all_frames'] = dict(zip(LAYERS, (kn.mean(0) / tot).round(4).tolist()))
        s['kept_share_mean_per_layer_frames_20_119'] = dict(zip(LAYERS, (kn[20:120].mean(0) / tot).round(4).tolist()))
    print(json.dumps(s), flush=True)
    Path(a.out_json).write_text(json.dumps({'name': a.name, 'block': a.block, 'ref': a.ref_npz,
                                            'model_dir': str(md), 'summary': s, 'per_frame': rows}, indent=1))


if __name__ == '__main__':
    main()
