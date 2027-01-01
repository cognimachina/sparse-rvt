"""Shared parts of one measurement trial on the Raspberry Pi 5, with the CPU-share check of other processes.

Power monitor, thermal and throttle readings and the energy integration:
12 PMIC rails by `vcgencmd pmic_read_adc`, one sample every 0.2 s, energy = trapezoid of the total power between
the start and the end of the 100 measured frames (power interpolated at the two boundaries).
"""
import csv
import json
import os
import re
import statistics
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

INTERVAL = 0.2
WARMUP = 20
MEASURED = 100


def read_power():
    output = subprocess.check_output(['vcgencmd', 'pmic_read_adc'], text=True, timeout=3)
    currents, voltages = {}, {}
    for line in output.splitlines():
        match = re.search(r'(\S+)_([AV])\s+\w+\(\d+\)=([\d.]+)', line)
        if match:
            name, unit, value = match.groups()
            if unit == 'A':
                currents[name] = float(value)
            else:
                voltages[name] = float(value)
    rails = currents.keys() & voltages.keys()
    if len(rails) != 12:
        raise RuntimeError(f'Unexpected rails: {rails}')
    return {name: currents[name] * voltages[name] for name in sorted(rails)}


class PowerMonitor:
    def __init__(self):
        self.rows = []
        self.stop_event = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        target = time.perf_counter()
        try:
            while not self.stop_event.is_set():
                t0 = time.perf_counter()
                power = read_power()
                t1 = time.perf_counter()
                self.rows.append({'time_s': (t0 + t1) / 2, 'total_W': sum(power.values()), **power})
                target += INTERVAL
                if target < t1:
                    target = t1 + INTERVAL
                self.stop_event.wait(max(0, target - time.perf_counter()))
        except Exception as exc:
            self.error = exc

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        if self.error:
            raise self.error


def wait_for_sample(monitor, boundary=None):
    deadline = time.perf_counter() + 5
    while time.perf_counter() < deadline:
        if monitor.error:
            raise monitor.error
        if monitor.rows:
            if boundary is None or monitor.rows[-1]['time_s'] >= boundary:
                return
        time.sleep(0.01)
    raise RuntimeError('Power sample timeout')


def integrate(rows, start, end, key):
    timestamps = np.array([r['time_s'] for r in rows])
    watts = np.array([r[key] for r in rows])
    assert timestamps[0] <= start
    assert timestamps[-1] >= end
    inside = (timestamps > start) & (timestamps < end)
    t = np.concatenate(([start], timestamps[inside], [end]))
    p = np.interp(t, timestamps, watts)
    energy = float(np.sum(np.diff(t) * (p[1:] + p[:-1]) / 2))
    return energy, int(inside.sum()), float(np.diff(t).max())


def thermal():
    root = Path('/sys/devices/system/cpu/cpu0/cpufreq')
    return [(p.read_text().strip() if p.exists() else None) for p in
            (Path('/sys/class/thermal/thermal_zone0/temp'), root / 'scaling_cur_freq', root / 'scaling_governor')]


def throttled():
    try:
        return subprocess.check_output(['vcgencmd', 'get_throttled'], text=True).strip()
    except FileNotFoundError:  # only on a machine without vcgencmd (syntax test)
        return 'unavailable'


def cpu_stat():
    """(busy, total) clock ticks of all CPUs from the first line of /proc/stat. busy = user + nice + system + irq +
    softirq + steal (guest time is inside user); total = busy + idle + iowait."""
    with open('/proc/stat') as f:
        v = [int(t) for t in f.readline().split()[1:]]
    busy = v[0] + v[1] + v[2] + v[5] + v[6] + v[7]
    return busy, busy + v[3] + v[4]


def own_ticks(pid='self'):
    """CPU clock ticks of a process: its threads (utime + stime) and its reaped children (cutime + cstime)."""
    with open(f'/proc/{pid}/stat') as f:
        s = f.read()
    rest = s[s.rindex(')') + 2:].split()
    return sum(int(t) for t in rest[11:15])


def save_csv(path, rows):
    assert rows
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def load_frames_np(npy, n=WARMUP + MEASURED):
    """Frames of a block with zero padding (bottom and right, to 256 x 320), float32."""
    data = np.load(npy, mmap_mode='r')
    frames = []
    for x in data[:n]:
        f = np.zeros((1, 20, 256, 320), dtype=np.float32)
        f[0, :, :240, :304] = np.asarray(x, dtype=np.float32)
        frames.append(f)
    return frames


def run_measured(step, out_dir, label, monitoring=True):
    """Step() runs one frame (it carries its own state). 20 warm-up + 100 measured frames.
    Returns the result dict (latency, power and energy fields) and writes the raw files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    thermal_start = thermal()
    throttle_start = throttled()
    cpu0, own0, tcpu0 = cpu_stat(), own_ticks(), time.perf_counter()
    monitor = PowerMonitor() if monitoring else None
    if monitor:
        monitor.start()
    try:
        if monitor:
            wait_for_sample(monitor)
        for _ in range(WARMUP):
            step()
        start = time.perf_counter()
        for _ in range(MEASURED):
            t0 = time.perf_counter()
            step()
            samples.append((time.perf_counter() - t0) * 1000)
        end = time.perf_counter()
        if monitor:
            wait_for_sample(monitor, end)
    finally:
        if monitor:
            monitor.stop()
    # other processes during the trial: CPU time of all CPUs minus the CPU time of this process (all its threads and
    # its reaped children, i.e. the vcgencmd calls of the power monitor), from the start of the warm-up until the
    # power monitor has stopped
    cpu1, own1, tcpu1 = cpu_stat(), own_ticks(), time.perf_counter()
    d_busy, d_total, d_own = cpu1[0] - cpu0[0], cpu1[1] - cpu0[1], own1 - own0
    cpu_check = {'cpu_window_s': tcpu1 - tcpu0, 'cpu_busy_ticks': d_busy, 'cpu_total_ticks': d_total,
                 'cpu_own_ticks': d_own, 'cpu_own_cores': d_own / max(d_total, 1) * (os.cpu_count() or 4),
                 'cpu_other_share': max(d_busy - d_own, 0) / max(d_total, 1)}
    assert len(samples) == MEASURED
    duration = end - start
    result = {'label': label, 'frames': len(samples), 'duration_s': duration,
              'median_ms': statistics.median(samples), 'mean_ms': statistics.mean(samples),
              'sd_ms': statistics.stdev(samples), 'p95_ms': float(np.percentile(samples, 95)),
              'min_ms': min(samples), 'max_ms': max(samples), **cpu_check}
    if monitor:
        energy, n_samples, max_gap = integrate(monitor.rows, start, end, 'total_W')
        core_energy, _, _ = integrate(monitor.rows, start, end, 'VDD_CORE')
        result.update({'mean_power_W': energy / duration, 'energy_total_J': energy,
                       'energy_frame_J': energy / len(samples), 'core_power_W': core_energy / duration,
                       'core_energy_frame_J': core_energy / len(samples), 'power_samples': n_samples,
                       'max_sample_gap_s': max_gap})
        save_csv(out_dir / f'{label}_power.csv', [{**r, 'time_s': r['time_s'] - start} for r in monitor.rows])
    thermal_end = thermal()
    result.update({'temp_start_mC': thermal_start[0], 'temp_end_mC': thermal_end[0],
                   'freq_start_kHz': thermal_start[1], 'freq_end_kHz': thermal_end[1],
                   'governor_start': thermal_start[2], 'governor_end': thermal_end[2],
                   'throttled_start': throttle_start, 'throttled_end': throttled()})
    save_csv(out_dir / f'{label}_latency.csv', [{'frame': i + 1, 'block_frame': WARMUP + i, 'latency_ms': v}
                                                for i, v in enumerate(samples)])
    (out_dir / f'{label}_result.json').write_text(json.dumps(result, indent=1))
    return result
