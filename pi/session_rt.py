"""Measurement session on the Raspberry Pi 5: the exported models in ONNX Runtime 1.32.0, latency and energy, with a
check of the CPU time of the other processes.

Protocol:
  - every trial is its own process (trial_rt.py): 20 warm-up + 100 measured frames of one block with carried state
    (zero state at frame 0); 12 PMIC rails by `vcgencmd pmic_read_adc` about every 0.2 s during the trial;
  - in every round all (configuration, block) pairs in random order (random.Random(42).sample per round);
  - BEFORE each trial (--precheck S, default 10 s; 0 = none): S-second windows of /proc/stat until the other
    processes used less than 1 % of all CPU time (cpu_probe.wait_quiet; gives up after 10 minutes and then runs the
    trial with the flag precheck_passed = 0);
  - DURING each trial: CPU time of all CPUs and of the trial process (its threads and reaped children) at the start
    and the end (trial_common.run_measured); a trial with other processes at 1 % or more is repeated at the end of
    its round (at most 3 attempts); every attempt is kept in trials_raw.csv with valid = 0 or 1;
  - --deadline HH:MM: no new trial after that time; --deadline-s S: a trial starts only if the time since the start
    plus the longest trial so far (plus the idle minute when it comes after the trials) stays within S;
  - latency = mean and SD of the trial medians; power and energy = mean and SD of the trial means (valid trials).
Locations (environment): RVT_PI_DIR = the repository root on the Pi (default: the parent of this folder), RVT_PY =
the Python of ONNX Runtime (default: this Python), RVT_LIB = the operator library (default
runtime/csrc/build/aarch64/librvt_ops.so), RVT_BLOCKS = the folder of the three blocks (default blocks/).
Usage: python session_rt.py OUT_DIR --part NAME --threads 4 --rounds 5
       --configs name=MODEL[:lib][:spin=S][:backend=B],... --blocks quiet,busy,typical [--idle before|after|both|none]
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trial_common import PowerMonitor, wait_for_sample, integrate, save_csv  # noqa: E402
import cpu_probe  # noqa: E402

A = os.environ.get('RVT_PI_DIR', str(Path(__file__).resolve().parents[1]))  # repository root
PY = os.environ.get('RVT_PY', sys.executable)
LIB = os.environ.get('RVT_LIB', f'{A}/runtime/csrc/build/aarch64/librvt_ops.so')
B = os.environ.get('RVT_BLOCKS', f'{A}/blocks')
BLOCK_FILES = {'quiet': f'{B}/gen1_pi_benchmark_128.npy', 'busy': f'{B}/gen1_pi_busy_block_128.npy',
               'typical': f'{B}/gen1_pi_typical_block_128.npy'}
IDLE_SECONDS = int(os.environ.get('RVT_IDLE_SECONDS', 60))
LIMIT = float(os.environ.get('RVT_LIMIT', 0.01))
MAX_ATTEMPTS = 3


def measure_idle(out, label):
    c0 = cpu_probe.cpu_stat()
    o0 = cpu_probe.own_ticks()
    monitor = PowerMonitor()
    monitor.start()
    try:
        wait_for_sample(monitor)
        start = time.perf_counter()
        time.sleep(IDLE_SECONDS)
        end = time.perf_counter()
        wait_for_sample(monitor, end)
    finally:
        monitor.stop()
    c1, o1 = cpu_probe.cpu_stat(), cpu_probe.own_ticks()
    e, n, gap = integrate(monitor.rows, start, end, 'total_W')
    ec, _, _ = integrate(monitor.rows, start, end, 'VDD_CORE')
    save_csv(out / f'idle_{label}.csv', [{**r, 'time_s': r['time_s'] - start} for r in monitor.rows])
    res = {'total_W': e / (end - start), 'VDD_CORE': ec / (end - start), 'samples': n, 'max_gap_s': gap,
           'cpu_other_share': max((c1[0] - c0[0]) - (o1 - o0), 0) / max(c1[1] - c0[1], 1),
           'cpu_all_share': (c1[0] - c0[0]) / max(c1[1] - c0[1], 1)}
    print('idle', label, json.dumps(res), flush=True)
    return res


def save_rows(path, rows):
    import csv
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval='', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def parse_configs(s):
    out = []
    for item in s.split(','):
        name, spec = item.split('=', 1)
        parts = spec.split(':')
        c = {'name': name, 'model': parts[0], 'lib': False, 'spin': None, 'backend': 'ort'}
        for p in parts[1:]:
            if p == 'lib':
                c['lib'] = True
            elif p.startswith('spin='):
                c['spin'] = int(p[5:])
            elif p.startswith('backend='):
                c['backend'] = p[8:]
        out.append(c)
    return out


def run_trial(c, block, label, trials_dir, a):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TMPDIR=f'{A}/tmp')
    if a.threads == 1:
        env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    cmd = [PY, f'{A}/pi/trial_rt.py', '--model', c['model'], '--label', label, '--out-dir', str(trials_dir),
           '--frames', BLOCK_FILES[block], '--threads', str(a.threads),
           '--spin', str(c['spin'] if c['spin'] is not None else a.spin)]
    if c['lib']:
        cmd += ['--lib', LIB, '--backend', c['backend'], '--rvt-threads', str(a.threads)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=A, env=env, capture_output=True, text=True)
    (trials_dir / f'{label}_console.log').write_text(p.stdout + p.stderr)
    if p.returncode != 0:
        print('TRIAL FAILED', label, p.returncode, p.stderr[-2000:], flush=True)
        return None
    res = json.loads([ln for ln in p.stdout.splitlines() if ln.startswith('RESULT ')][-1][7:])
    res['wall_s'] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir')
    ap.add_argument('--part', required=True)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--spin', type=int, default=1)
    ap.add_argument('--rounds', type=int, default=5)
    ap.add_argument('--configs', required=True)
    ap.add_argument('--blocks', default='quiet,busy')
    ap.add_argument('--idle', default='both', choices=['before', 'after', 'both', 'none'])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--deadline', default='', help='HH:MM local time: no new trial after it (summary and idle still '
                                                     'written)')
    ap.add_argument('--deadline-s', type=float, default=0.0, help='seconds from the start of this script; '
                    'a trial starts only if the elapsed time plus the longest trial so far stays within it (0 = none)')
    ap.add_argument('--precheck', type=float, default=10.0, help='length of the pre-check window before '
                    'each trial in seconds (0 = no pre-check)')
    a = ap.parse_args()
    t_script = time.time()
    longest = 0.0
    out = Path(a.out_dir) / a.part
    trials_dir = out / 'trials'
    trials_dir.mkdir(parents=True, exist_ok=True)
    configs = parse_configs(a.configs)
    blocks = a.blocks.split(',')
    pairs = [(c['name'], blk) for c in configs for blk in blocks]
    cfg_by_name = {c['name']: c for c in configs}
    meta = {'start': time.strftime('%F %T'), 'part': a.part, 'configs': configs, 'blocks': blocks,
            'block_files': {b: BLOCK_FILES[b] for b in blocks}, 'rounds': a.rounds, 'seed': a.seed,
            'threads': a.threads, 'spin': a.spin, 'limit_other_share': LIMIT, 'max_attempts': MAX_ATTEMPTS,
            'precheck_s': a.precheck, 'deadline_s': a.deadline_s}
    (out / 'metadata.json').write_text(json.dumps(meta, indent=1))
    idle_before = measure_idle(out, 'before') if a.idle in ('before', 'both') else None
    deadline = None
    if a.deadline:
        hh, mm = (int(v) for v in a.deadline.split(':'))
        lt = time.localtime()
        deadline = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, hh, mm, 0, 0, 0, -1))
        if deadline < time.time() - 6 * 3600:  # a deadline after midnight
            deadline += 86400
    rng = random.Random(a.seed)
    results, prechecks = [], []
    stopped = False
    for rnd in range(1, a.rounds + 1):
        if stopped:
            break
        order = rng.sample(pairs, len(pairs))
        # a trial with other processes at 1 % or more is tried again at the END of its round (not at once: the
        # other processes come in bursts), at most MAX_ATTEMPTS times
        queue = [(pos, name, blk, 1) for pos, (name, blk) in enumerate(order, 1)]
        while queue:
            pos, name, blk, attempt = queue.pop(0)
            if deadline and time.time() > deadline:
                print(time.strftime('%T'), 'DEADLINE reached: no new trial', flush=True)
                stopped = True
                break
            idle_end = IDLE_SECONDS + 5 if a.idle in ('after', 'both') else 0  # the idle minute after the trials
            if a.deadline_s and time.time() - t_script + longest + idle_end > a.deadline_s:
                print(time.strftime('%T'), f'DEADLINE_S reached ({time.time() - t_script:.0f} s + longest trial '
                      f'{longest:.1f} s > {a.deadline_s:.0f} s): no new trial', flush=True)
                stopped = True
                break
            c = cfg_by_name[name]
            label = f'r{rnd}_{name}_{blk}' + (f'_a{attempt}' if attempt > 1 else '')
            print(time.strftime('%T'), 'trial', rnd, pos, name, blk, 'attempt', attempt, flush=True)
            if a.precheck > 0:
                passed, checks = cpu_probe.wait_quiet(LIMIT, a.precheck, float(os.environ.get('RVT_GIVE_UP', 600.0)))
            else:  # no pre-check (precheck_passed = -1)
                passed, checks = -1, []
            for ch in checks:
                prechecks.append({'label': label, **{k: v for k, v in ch.items() if k != 'top_processes'},
                                  'top': '; '.join(f"{p['user']}:{p['comm']}:{p['ticks']}"
                                                   for p in ch['top_processes'][:5])})
            save_rows(out / 'prechecks.csv', prechecks)
            res = run_trial(c, blk, label, trials_dir, a)
            if res is None:
                continue
            longest = max(longest, res['wall_s'])
            res.update({'round': rnd, 'order': pos, 'config': name, 'block': blk, 'attempt': attempt,
                        'precheck_passed': int(passed), 'precheck_windows': len(checks),
                        'precheck_last_other_share': checks[-1]['other_share'] if checks else ''})
            res['valid'] = int(res['cpu_other_share'] < LIMIT)
            results.append(res)
            save_rows(out / 'trials_raw.csv', results)
            print(time.strftime('%T'), f"  median {res['median_ms']:.2f} ms, power {res['mean_power_W']:.3f} W, "
                  f"energy {res['energy_frame_J']:.4f} J, other {100 * res['cpu_other_share']:.2f} %, "
                  f"own {res['cpu_own_cores']:.2f} cores, temp {res['temp_end_mC']}, {res['throttled_end']}",
                  flush=True)
            if not res['valid'] and attempt < MAX_ATTEMPTS:
                queue.append((pos, name, blk, attempt + 1))
    idle_after = measure_idle(out, 'after') if a.idle in ('after', 'both') else None
    idle = None
    if idle_before and idle_after:
        idle = {k: (idle_before[k] + idle_after[k]) / 2 for k in ('total_W', 'VDD_CORE')}
    summary = []
    for name, blk in pairs:
        rows = [r for r in results if r['config'] == name and r['block'] == blk and r['valid']]
        if not rows:
            continue
        rec = {'config': name, 'block': blk, 'trials': len(rows),
               'discarded': sum(1 for r in results if r['config'] == name and r['block'] == blk and not r['valid'])}
        for key in ('median_ms', 'mean_ms', 'mean_power_W', 'energy_frame_J', 'core_power_W', 'cpu_other_share',
                    'cpu_own_cores'):
            vals = [r[key] for r in rows]
            rec[f'{key}_mean'] = statistics.mean(vals)
            rec[f'{key}_sd'] = statistics.stdev(vals) if len(vals) > 1 else float('nan')
        rec['cpu_other_share_max'] = max(r['cpu_other_share'] for r in rows)
        if idle:
            net = [(r['energy_total_J'] - idle['total_W'] * r['duration_s']) / r['frames'] for r in rows]
            rec['net_energy_frame_J_mean'] = statistics.mean(net)
            rec['net_energy_frame_J_sd'] = statistics.stdev(net) if len(net) > 1 else float('nan')
        summary.append(rec)
        print('SUMMARY', json.dumps(rec), flush=True)
    save_rows(out / 'summary.csv', summary)
    meta.update({'end': time.strftime('%F %T'), 'stopped_by_deadline': stopped, 'deadline': a.deadline,
                 'idle_before': idle_before, 'idle_after': idle_after,
                 'idle_used_W': idle,
                 'cpu_other_share_max_valid_trials': max((r['cpu_other_share'] for r in results if r['valid']),
                                                         default=None),
                 'cpu_other_share_max_all_trials': max((r['cpu_other_share'] for r in results), default=None),
                 'discarded_trials': [r['label'] for r in results if not r['valid']]})
    (out / 'metadata.json').write_text(json.dumps(meta, indent=1))
    print('PART_DONE', a.part, flush=True)


if __name__ == '__main__':
    main()
