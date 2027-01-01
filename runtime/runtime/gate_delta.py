"""Correctness gate of the dl_* models in ONNX Runtime with the custom operators, against the reference of the
PyTorch code (pytorch/tools/reference.py, plain PyTorch, same rule, weights and rest state).

Both engines run their own recurrence over the 128 frames of a block (zero state at frame 0, state carried).
Per frame:
  - the 4 stage masks of the runtime against the stage activity maps of the reference (stage 1 = flag E; the window and
    the grid layer of a stage use the map of their stage), the flag W, and with the stage-1 rule the set of tokens the
    stage-1 LSTM updated; for every token where the update flags differ, the distance mean|h_prev - h*| on both sides
    and its margin to eps (a near-tie of the free-running recurrence or a logic error);
  - the statistics of every block of the runtime (kept tokens, sum of K_p^2, largest K_p, partitions with K_p > 0)
    against the same numbers from the reference stage map;
  - the detector output, the states at frames 0, 32, 64, 96, 127, and the detections after the confidence filter (0.1)
    and NMS (0.45): "identical" = same number, same classes, boxes within 0.01 px, scores within 1e-4.
Usage: PYTHONPATH=. python runtime/gate_delta.py NAME MODEL_DIR REF_NPZ BLOCK OUT_JSON [--threads 2] [--frames 128]
       [--eps EPS]; NAME = dl_* (NAME.onnx and NAME_debug.onnx in MODEL_DIR), or act_*_all / dense (dense reference).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from runtime.active_common import load_block, stats_np, LAYERS
from runtime.common import STATE_NAMES, zero_states_np
from runtime.delta_common import BLOCKS
from runtime.export_active import ort_session
from runtime.gate_active import detections, dets_compare, HW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('model_dir')
    ap.add_argument('ref_npz')
    ap.add_argument('block', choices=list(BLOCKS))
    ap.add_argument('out_json')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--frames', type=int, default=128)
    ap.add_argument('--eps', type=float, default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    md = Path(a.model_dir)
    dense = a.name == 'dense'
    delta = a.name.startswith('dl_')
    sess = ort_session(md / f'{a.name}.onnx', a.threads)
    dbg = None if dense else ort_session(md / f'{a.name}_debug.onnx', a.threads)
    ref = np.load(a.ref_npz)
    rinfo = json.loads(str(ref['info_json'])) if 'info_json' in ref.files else {}
    eps = a.eps if a.eps is not None else rinfo.get('s1_eps')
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
            row['states'] = max(max(float(np.abs(o[1 + 2 * j] - ref[f'h{j + 1}_{i}']).max()),
                                    float(np.abs(o[2 + 2 * j] - ref[f'c{j + 1}_{i}']).max())) for j in range(4))
        row.update(dets_compare(detections(rdet), detections(o[0])))
        if not dense:
            d = dbg.run(None, {'x': x, **dict(zip(STATE_NAMES, sd))})
            sd = d[1:9]
            row['debug_vs_timed'] = float(max(np.abs(p - q).max() for p, q in zip(o[:9], d[:9])))
            masks = [m.astype(bool) for m in d[9:13]]
            if delta:
                w1, upd, dist = d[13].astype(bool), d[14].astype(bool), d[15]
                stats = d[16:24]
            else:
                stats = d[13:21]
            if f'stage_{i}_0' in ref.files:
                sm = [ref[f'stage_{i}_{s}'] for s in range(4)]
            else:
                assert a.name.endswith('_all'), 'a dense reference has no masks: only for the *_all control models'
                sm = [np.ones((1, *HW[2 * s]), dtype=bool) for s in range(4)]
            lm = [sm[j // 2] for j in range(8)]
            row['stage_masks_equal'] = [bool(np.array_equal(masks[s], sm[s])) for s in range(4)]
            row['layer_kept_equal'] = [bool(np.array_equal(masks[j // 2], lm[j])) for j in range(8)]
            row['layer_kept_n'] = [int(m.sum()) for m in lm]
            row['stats_equal'] = [bool(np.array_equal(stats[j], stats_np(lm[j], window=j % 2 == 0))) for j in range(8)]
            if delta and f's1W_{i}' in ref.files:
                rw, rupd, rdist = ref[f's1W_{i}'], ref[f's1upd_{i}'], ref[f's1dist_{i}']
                row['W_equal'] = bool(np.array_equal(w1, rw))
                row['W_n'] = [int(rw.sum()), int(w1.sum())]
                row['upd_n'] = [int(rupd.sum()), int(upd.sum())]
                diff = upd != rupd
                row['upd_diff'] = int(diff.sum())
                row['dist_max_abs_diff'] = float(np.abs(dist - rdist).max())
                if row['upd_diff']:
                    idx = np.argwhere(diff)
                    row['upd_diff_tokens'] = [
                        {'token': [int(v) for v in t[1:]], 'ref_upd': bool(rupd[tuple(t)]), 'rt_upd': bool(upd[tuple(t)]),
                         'ref_dist': float(rdist[tuple(t)]), 'rt_dist': float(dist[tuple(t)]),
                         'E': bool(ref[f's1E_{i}'][tuple(t)]), 'W': bool(rw[tuple(t)]),
                         'margin_ref': None if eps is None else float(rdist[tuple(t)] - eps)} for t in idx[:50]]
            elif delta:
                row['upd_n'] = [None, int(upd.sum())]
                row['W_n'] = [None, int(w1.sum())]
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
        if delta and 'W_equal' in rows[0]:
            s['frames_W_equal'] = sum(r['W_equal'] for r in rows)
            s['frames_upd_equal'] = sum(r['upd_diff'] == 0 for r in rows)
            s['upd_diff_token_frames'] = sum(r['upd_diff'] for r in rows)
            s['dist_max_abs_diff'] = max(r['dist_max_abs_diff'] for r in rows)
            margins = [abs(t['margin_ref']) for r in rows for t in r.get('upd_diff_tokens', []) if t['margin_ref'] is not None]
            s['upd_diff_largest_abs_margin_to_eps'] = max(margins, default=None)
            n1 = 64 * 80
            for key, lo, hi in (('all_frames', 0, len(rows)), ('frames_20_119', 20, min(120, len(rows)))):
                rr = rows[lo:hi]
                s[f's1_share_{key}'] = {
                    'E': round(float(np.mean([r['layer_kept_n'][0] for r in rr])) / n1, 4),
                    'W': round(float(np.mean([r['W_n'][1] for r in rr])) / n1, 4),
                    'updated': round(float(np.mean([r['upd_n'][1] for r in rr])) / n1, 4)}
        elif delta:
            n1 = 64 * 80
            for key, lo, hi in (('all_frames', 0, len(rows)), ('frames_20_119', 20, min(120, len(rows)))):
                rr = rows[lo:hi]
                s[f's1_share_{key}'] = {'E': round(float(np.mean([r['layer_kept_n'][0] for r in rr])) / n1, 4),
                                        'updated': round(float(np.mean([r['upd_n'][1] for r in rr])) / n1, 4)}
    print(json.dumps(s), flush=True)
    Path(a.out_json).write_text(json.dumps({'name': a.name, 'block': a.block, 'ref': a.ref_npz, 'model_dir': str(md),
                                            'eps': eps, 'summary': s, 'per_frame': rows}, indent=1))


if __name__ == '__main__':
    main()
