# Third-party notices

## Neural Deformable Optimizer

The solver, its configuration and the pretrained checkpoint come from
[zhojyu/nedo](https://github.com/zhojyu/nedo/tree/50b39c715a5ccbe2599a58eaea6a425e58de780c).
The upstream authors are Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen.
See their [project page](https://zhoujingyu.com/nedo/) and the original
[Apache License 2.0](third_party/NeDO-LICENSE).

The build copies the Python modules under `nedo/`, `config.yaml`, the upstream
`LICENSE` and `checkpoints/2026-12-08.pt` into `.runtime/upstream/`.
The checkpoint SHA-256 is `5df65e05d5b5f9247aa3b35abc78bd22505d395375afcaa14f8263476f85762a`.
The model parameters are unchanged. The CUDA build keeps the upstream code intact.

The Ascend build applies [portable.patch](third_party/portable.patch). The patch
marks the six modified files, defers imports of CUDA-only code, permits a CPU
contact detector and launches Warp kernels on CPU. NeDO-API supplies the CPU
collision adapter and the FP32 learned optimizer execution path separately.
It uses the upstream solver structures, normalization and model operations.

## Blender adapter

The modules in `nedo_api/worker` adapt the standalone cloth worker maintained with
[Blender-Kimodo-NeDO](https://github.com/Moeary/Blender-Kimodo-NeDO). The service
uses its numerical controls and NPZ schema without requiring Blender or its UI.

## Runtime dependencies

The packages resolved in `pixi.lock` retain their own licenses and notices in the
installed environment. These include PyTorch, NVIDIA Warp, Triton on CUDA and
torch-npu on Ascend. The Ascend service image expects compatible CANN and driver
libraries supplied locally by the operator. Neither CANN nor the host driver is
bundled with this project.

The optional activation in `experiments/ascendc_gelu` contains project source
for an AscendC vector kernel and a PyTorch custom operator. Building it requires
the user's CANN compiler, headers and libraries and a matching torch-npu C++ ABI.
The checkout contains no precompiled extension or vendor header copies.
