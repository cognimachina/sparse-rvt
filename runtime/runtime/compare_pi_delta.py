"""The gate with the Pi's own build: the dumps of the debug models made on the Raspberry Pi (pi/prep.sh,
trial_rt.py --dump 128: all outputs of every frame, the states at frames 0, 32, 64, 96, 127) against the references of
the PyTorch code (scripts/reference.sh). Same comparisons as runtime/gate_delta.py (stage masks, flag W, stage-1
update flags, block statistics, detections, states).
Usage: PYTHONPATH=. python runtime/compare_pi_delta.py DUMP_DIR REF_DIR OUT_JSON
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from runtime.active_common import stats_np
from runtime.gate_active import detections, dets_compare, HW

REF = 'gate/ref'  # set from the command line


def ref_path(model, block):
    if model.startswith('act_') and model.endswith('_all'):
        return f'{REF}/ref_dense_lnone_s1off_{block}.npz', None
    m = re.fullmatch(r'dl_(any|frac25|top50)_(live|e03|e003)_\w{4}', model)
    rule, s1 = m.group(1), m.group(2)
    if s1 == 'live':
        return f'{REF}/ref_{rule}_l234_s1off_{block}.npz', None
    eps = {'e03': 0.03, 'e003': 0.003}[s1]
    return f'{REF}/ref_{rule}_l1234_s1{eps}_{block}.npz', eps


def compare(dump, model, block):
    rp, eps = ref_path(model, block)
    ref = np.load(rp)
    d = np.load(dump)
    delta = model.startswith('dl_')
    n = len([k for k in d.files if k.endswith('_det')])
    rows = []
    for i in range(n):
        g = lambda k: d[f'f{i}_{k}']  # noqa: E731
        det = g('det')
        rdet = ref[f'det_{i}']
        row = {'frame': i, 'det': float(np.abs(det - rdet).max())}
        if f'f{i}_h1_out' in d.files and f'h1_{i}' in ref.files:
            row['states'] = max(max(float(np.abs(g(f'h{j + 1}_out') - ref[f'h{j + 1}_{i}']).max()),
                                    float(np.abs(g(f'c{j + 1}_out') - ref[f'c{j + 1}_{i}']).max())) for j in range(4))
        row.update(dets_compare(detections(rdet), detections(det)))
        masks = [g(f'm{s + 1}').astype(bool) for s in range(4)]
        if f'stage_{i}_0' in ref.files:
            sm = [ref[f'stage_{i}_{s}'] for s in range(4)]
        else:
            sm = [np.ones((1, *HW[2 * s]), dtype=bool) for s in range(4)]
        row['stage_masks_equal'] = [bool(np.array_equal(masks[s], sm[s])) for s in range(4)]
        row['stats_equal'] = [bool(np.array_equal(g(f'stats_{j + 1}'), stats_np(sm[j // 2], window=j % 2 == 0)))
                              for j in range(8)]
        if delta and f's1W_{i}' in ref.files:
            w1, upd, dist = g('w1').astype(bool), g('upd').astype(bool), g('dist')
            row['W_equal'] = bool(np.array_equal(w1, ref[f's1W_{i}']))
            row['upd_diff'] = int((upd != ref[f's1upd_{i}']).sum())
            row['dist_max_abs_diff'] = float(np.abs(dist - ref[f's1dist_{i}']).max())
        rows.append(row)
    s = {'model': model, 'block': block, 'ref': rp, 'frames': n, 'det_max_abs_diff': max(r['det'] for r in rows),
         'states_max_abs_diff_at_checked_frames': max((r['states'] for r in rows if 'states' in r), default=None),
         'frames_dets_identical': sum(r['identical'] for r in rows),
         'detections_ref_pi': [sum(r['n_det'][0] for r in rows), sum(r['n_det'][1] for r in rows)],
         'box_max_diff': max((r.get('box_max_diff', 0.0) for r in rows), default=0.0),
         'score_max_diff': max((r.get('score_max_diff', 0.0) for r in rows), default=0.0),
         'frames_all_stage_masks_equal': sum(all(r['stage_masks_equal']) for r in rows),
         'frames_all_stats_equal': sum(all(r['stats_equal']) for r in rows)}
    if rows and 'W_equal' in rows[0]:
        s['frames_W_equal'] = sum(r['W_equal'] for r in rows)
        s['frames_upd_equal'] = sum(r['upd_diff'] == 0 for r in rows)
        s['upd_diff_token_frames'] = sum(r['upd_diff'] for r in rows)
        s['dist_max_abs_diff'] = max(r['dist_max_abs_diff'] for r in rows)
    return s, rows


def main():
    global REF
    ddir, REF, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    res = []
    for f in sorted(ddir.glob('dump*_dump.npz')):
        m = re.fullmatch(r'(dump1?)_(.+)_(quiet|busy|typical)_dump\.npz', f.name)
        if not m:
            continue
        model, block = m.group(2), m.group(3)
        s, _ = compare(f, model, block)
        s['threads'] = 1 if m.group(1) == 'dump1' else 4
        res.append(s)
        keys = ('frames_dets_identical', 'frames_all_stage_masks_equal', 'frames_all_stats_equal', 'frames_W_equal',
                'frames_upd_equal', 'upd_diff_token_frames', 'box_max_diff', 'score_max_diff')
        print(f"{model:28s} {block:8s} t{s['threads']}", {k: s[k] for k in keys if k in s}, flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
