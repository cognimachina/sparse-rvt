# Gate of the method N1 (dl_any_e03_esgg, fine-tuned RVT-T run 1)

Each engine runs its own recurrence over the 128 frames of a block (zero state at frame 0). Reference: the PyTorch
model (pytorch/tools/reference.py) with the same weights and rest state. "Identical detections": the same number and
classes, boxes within 0.01 px, scores within 1e-4, after the confidence filter (0.1) and NMS (0.45).

## x86 PC build (scripts/gate.sh, ONNX Runtime 1.32.0, 2 threads)

| Block | Frames with identical detections | Stage masks equal | Stage-1 W equal | Stage-1 update flags equal | Detections (ref = runtime) | Largest difference: detector output / states / box px / score |
|---|---|---|---|---|---|---|
| quiet | 128 / 128 | 128 / 128 | 128 / 128 | 128 / 128 | 345 = 345 | 2.3e-04 / 1.2e-04 / 9.2e-05 / 1.2e-06 |
| typical | 128 / 128 | 128 / 128 | 128 / 128 | 128 / 128 | 372 = 372 | 1.6e-04 / 2.1e-04 / 3.1e-05 / 1.2e-06 |
| busy | 128 / 128 | 128 / 128 | 128 / 128 | 128 / 128 | 510 = 510 | 4.1e-04 / 9.9e-05 / 8.8e-05 / 1.3e-06 |

## Raspberry Pi 5 build (pi/prep.sh dumps, runtime/runtime/compare_pi_delta.py)

| Block | Threads | Frames with identical detections | Stage masks equal | Stage-1 W equal | Stage-1 update flags equal | Largest difference: detector output / box px / score |
|---|---|---|---|---|---|---|
| quiet | 4 | 128 / 128 | 128 / 128 | 128 / 128 | 128 / 128 | 2.3e-04 / 6.1e-05 / 1.4e-06 |
| typical | 4 | 128 / 128 | 128 / 128 | 128 / 128 | 128 / 128 | 1.8e-04 / 3.1e-05 / 1.3e-06 |
| busy | 4 | 128 / 128 | 128 / 128 | 128 / 128 | 128 / 128 | 3.1e-04 / 7.4e-05 / 2.0e-06 |
| busy | 1 | 128 / 128 | 128 / 128 | 128 / 128 | 128 / 128 | 3.1e-04 / 6.9e-05 / 2.0e-06 |

## Share of active tokens per layer (mean over the measured frames 21 to 120 of each block)

| Block | S1-W | S1-G | S2-W | S2-G | S3-W | S3-G | S4-W | S4-G |
|---|---|---|---|---|---|---|---|---|
| quiet | 3.9 % | 3.9 % | 12.3 % | 12.3 % | 35.4 % | 35.4 % | 76.1 % | 76.1 % |
| typical | 31.1 % | 31.1 % | 49.1 % | 49.1 % | 70.8 % | 70.8 % | 95.7 % | 95.7 % |
| busy | 52.3 % | 52.3 % | 64.2 % | 64.2 % | 76.8 % | 76.8 % | 94.5 % | 94.5 % |
