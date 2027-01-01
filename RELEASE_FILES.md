# Release files

Weights and exported models are not in the repository. They are attached to the release of this repository. Put
them in a folder `downloads/` (the commands of README.md use this name) and check them with `sha256sum -c`.

| File | Bytes | sha256 | Content |
|---|---|---|---|
| `rvt-t_sparse_ft20k_run1.ckpt` | 53,287,688 | `8c2785c2af10db07a179a7ac0afb18815fed4e48aee6bd97c61ca71e38a9059e` | RVT-T fine-tuned with the method (20,000 steps from the published RVT-T weights, run 1); PyTorch Lightning checkpoint |
| `dl_any_e03_esgg.onnx` | 18,006,573 | `0a16f3c13e864c1b25752a7983e3a243318618c3b90c0bd24bc7170f701d2602` | the method exported from this checkpoint, with the custom operators (`runtime/csrc/rvt_ops.cpp`) |
| `dl_any_e03_esgg_debug.onnx` | 18,033,368 | `afbd4a0e99c4c3351d3c0d9f56fd90a7871a397a7bb783ff416ddf0b2ab1f331` | the same model with the masks, flags and block statistics as extra outputs (for the gate) |

`sha256sum` lines:

```
8c2785c2af10db07a179a7ac0afb18815fed4e48aee6bd97c61ca71e38a9059e  rvt-t_sparse_ft20k_run1.ckpt
0a16f3c13e864c1b25752a7983e3a243318618c3b90c0bd24bc7170f701d2602  dl_any_e03_esgg.onnx
afbd4a0e99c4c3351d3c0d9f56fd90a7871a397a7bb783ff416ddf0b2ab1f331  dl_any_e03_esgg_debug.onnx
```

To come: the fine-tuned checkpoints of RVT-S and RVT-B and their exported models.

The published RVT weights (`rvt-t.ckpt`, `rvt-s.ckpt`, `rvt-b.ckpt`) and the preprocessed Gen1 dataset come from the
RVT repository (https://github.com/uzh-rpg/RVT). The `rvt-t.ckpt` used here has the sha256
`05f67827744575fac7f840508d360bdeb16d25302e06165c53b6e84b3ef305f9`.
