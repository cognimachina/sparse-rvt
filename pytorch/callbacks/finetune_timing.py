"""Per-step timing and health log for smoke runs (local CSV, no outside service).

One row per training step:
- data_wait_s: from the end of the previous step to the start of this one (time the GPU waits for the loader;
  time spent in validation is not counted),
- compute_s: from the start to the end of this step (forward, backward, optimizer), after cuda.synchronize,
- loss, the learning rate, the AMP loss scale after the step (it halves when the GradScaler skips a step),
- grads_finite / n_nonfinite: all parameter gradients finite when the optimizer step is about to run
  (gradients are already unscaled at that point with native AMP in PL 1.8),
- peak GPU memory allocated / reserved by PyTorch since the start of training.
"""
import csv
import time
from pathlib import Path

import torch
from pytorch_lightning.callbacks import Callback


class StepTimingCallback(Callback):
    def __init__(self, out_path: str):
        super().__init__()
        self.out_path = Path(out_path)
        self._file = None
        self._writer = None
        self._t0 = self._t_end = self._t_start = None
        self._n_bad = None

    def on_train_start(self, trainer, pl_module):
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.out_path, 'w', newline='')
        self._writer = csv.writer(self._file)
        self._writer.writerow(['step', 'wall_s', 'data_wait_s', 'compute_s', 'loss', 'lr', 'amp_scale',
                               'grads_finite', 'n_nonfinite', 'gpu_max_alloc_mb', 'gpu_max_reserved_mb'])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self._t0 = self._t_end = time.perf_counter()

    def on_train_batch_start(self, trainer, pl_module, *args, **kwargs):
        torch.cuda.synchronize()
        self._t_start = time.perf_counter()
        self._n_bad = None

    def on_before_optimizer_step(self, trainer, pl_module, *args, **kwargs):
        n_bad = 0
        for p in pl_module.parameters():
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                n_bad += 1
        self._n_bad = n_bad

    def on_train_batch_end(self, trainer, pl_module, outputs, *args, **kwargs):
        torch.cuda.synchronize()
        t = time.perf_counter()
        loss = float('nan')
        if isinstance(outputs, dict) and 'loss' in outputs:
            loss = float(outputs['loss'])
        scaler = getattr(trainer.precision_plugin, 'scaler', None)
        scale = scaler.get_scale() if scaler is not None else float('nan')
        lr = trainer.optimizers[0].param_groups[0]['lr']
        self._writer.writerow([
            trainer.global_step, round(t - self._t0, 4), round(self._t_start - self._t_end, 4),
            round(t - self._t_start, 4), loss, lr, scale,
            None if self._n_bad is None else self._n_bad == 0, self._n_bad,
            torch.cuda.max_memory_allocated() // 2 ** 20, torch.cuda.max_memory_reserved() // 2 ** 20])
        self._file.flush()
        self._t_end = t

    def on_validation_end(self, trainer, pl_module):
        torch.cuda.synchronize()
        self._t_end = time.perf_counter()

    def on_train_end(self, trainer, pl_module):
        if self._file is not None:
            self._file.close()
