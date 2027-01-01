"""Profiled runs (one per model, block and thread count): ONNX Runtime's own profiler (per-node times) and the
phase timers of the operators, 20 warm-up + 100 frames, no power monitor. Before each run the 1 % pre-check of the
other processes (cpu_probe.wait_quiet; --precheck S, default 10 s, 0 = none); the share of the other processes during
the run is recorded (trial_common.run_measured); a run at 1 % or more is repeated once (both kept in
profile_runs.csv). --deadline-s S: a run starts only if the elapsed time plus the longest run so far stays within S.
Usage: python profile_runs.py OUT_DIR --configs name=MODEL[:lib],... --blocks quiet,busy,typical
       --threads 4,1 [--deadline HH:MM]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpu_probe  # noqa: E402
from session_rt import A, PY, LIB, BLOCK_FILES, parse_configs, save_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir')
    ap.add_argument('--configs', required=True)
    ap.add_argument('--blocks', default='quiet,busy,typical')
    ap.add_argument('--threads', default='4,1')
    ap.add_argument('--deadline', default='')
    ap.add_argument('--deadline-s', type=float, default=0.0)
    ap.add_argument('--precheck', type=float, default=10.0)
    a = ap.parse_args()
    t_script = time.time()
    longest = 0.0
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    deadline = None
    if a.deadline:
        hh, mm = (int(v) for v in a.deadline.split(':'))
        lt = time.localtime()
        deadline = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, hh, mm, 0, 0, 0, -1))
        if deadline < time.time() - 6 * 3600:  # a deadline after midnight
            deadline += 86400
    rows = []
    for thr in [int(t) for t in a.threads.split(',')]:
        for c in parse_configs(a.configs):
            for blk in a.blocks.split(','):
                for attempt in (1, 2):
                    if deadline and time.time() > deadline or (
                            a.deadline_s and time.time() - t_script + longest > a.deadline_s):
                        print(time.strftime('%T'), 'DEADLINE reached: no new profiled run', flush=True)
                        save_rows(out / 'profile_runs.csv', rows)
                        return
                    label = f"prof_t{thr}_{c['name']}_{blk}" + (f'_a{attempt}' if attempt > 1 else '')
                    if a.precheck > 0:
                        passed, checks = cpu_probe.wait_quiet(0.01, a.precheck, 600.0)
                    else:  # no pre-check
                        passed, checks = -1, []
                    t_run = time.time()
                    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TMPDIR=f'{A}/tmp')
                    if thr == 1:
                        env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
                    cmd = [PY, f'{A}/pi/trial_rt.py', '--model', c['model'], '--label', label, '--out-dir',
                           str(out), '--frames', BLOCK_FILES[blk], '--threads', str(thr), '--no-power',
                           '--profile', str(out / f'ort_{label}')]
                    if c['lib']:
                        cmd += ['--lib', LIB, '--rvt-threads', str(thr)]
                    p = subprocess.run(cmd, cwd=A, env=env, capture_output=True, text=True)
                    longest = max(longest, time.time() - t_run)
                    (out / f'{label}_console.log').write_text(p.stdout + p.stderr)
                    if p.returncode != 0:
                        print('PROFILE RUN FAILED', label, p.stderr[-1500:], flush=True)
                        break
                    res = json.loads([ln for ln in p.stdout.splitlines() if ln.startswith('RESULT ')][-1][7:])
                    row = {'label': label, 'config': c['name'], 'block': blk, 'threads': thr, 'attempt': attempt,
                           'precheck_passed': int(passed),
                           'precheck_last_other_share': checks[-1]['other_share'] if checks else '',
                           'wall_s': time.time() - t_run,
                           'median_ms': res['median_ms'], 'cpu_other_share': res['cpu_other_share'],
                           'valid': int(res['cpu_other_share'] < 0.01), 'ort_profile': res.get('ort_profile', '')}
                    rows.append(row)
                    save_rows(out / 'profile_runs.csv', rows)
                    print(time.strftime('%T'), label, f"median {res['median_ms']:.2f} ms (with the profiler), other "
                          f"{100 * res['cpu_other_share']:.2f} %", flush=True)
                    if row['valid']:
                        break
    print('PROFILES_DONE', flush=True)


if __name__ == '__main__':
    main()
