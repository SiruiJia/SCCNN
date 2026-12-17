# SCCNN

Primary Visual Cortex-Inspired Hardware-Friendly Image Fusion System for Edge Platforms

## Fuse a pair of images with PyTorch

The pretrained checkpoint is included. Image inference supports CPU and CUDA.

```bash
git clone https://github.com/SiruiJia/SCCNN.git
cd SCCNN/gpu
python -m pip install torch numpy opencv-python
```

For GPU inference, use a CUDA-compatible PyTorch installation. Place registered image pairs in two directories, for example `data/ir/00004N.png` and `data/vi/00004N.png` under the repository root. Use matching file names and image dimensions. The script pairs files by sorted position and stops at the shorter list. Check for missing or extra images first.

In [gpu/fuse.py](gpu/fuse.py), replace the four existing path assignments at their original locations. Set the checkpoint path **before** the call to `torch.load`. These paths assume the working directory is `gpu/`.

```python
ckpt_path = "model/sccnn.pth"
ir_dir = "../data/ir"
vi_dir = "../data/vi"
save_dir = "../results"
```

Run `python fuse.py`. The example produces `results/fused_00004N.png`. The script reads both images in grayscale, scales the inputs to [0, 1], and applies per-image min–max normalization to save an 8-bit grayscale result. The datasets are not bundled.

## Export ONNX for deployment

The supplied ONNX and PyTorch files have different first-layer weights. For a controlled comparison, export a fresh model from the same checkpoint used for the PyTorch reference and build all device engines from that export.

1. From `gpu/`, install `onnx` and the exporter dependencies for your PyTorch version.
2. In [export_onnx.py](gpu/export_onnx.py), replace the checkpoint-loading line with `checkpoint = torch.load("model/sccnn.pth", map_location="cuda")`. The supplied checkpoint is a state dictionary. The export script uses CUDA.
3. Run `python export_onnx.py`. The script requests opset 11 and writes `fusion_model.onnx` and `fusion_model_with_shape.onnx` in the current directory. Inputs are `IR` and `VIS`, each float32 with shape `[1, 1, 256, 256]`.
4. For Jetson, build a TensorRT engine for the target device. For Ascend, use ATC with the target SoC and installed CANN version. Record the precision settings for each build.

To inspect the existing ONNX example separately, extract `gpu/model/fusion_model.onnx.zip` in its directory.

## Run Ascend video inference

Use a compatible Ascend device with CANN, ais_bench, NumPy and OpenCV. Extract `npu/sccnn.om.zip` in place or supply a compatible OM compiled from your own export.

- In [fuse_all.py](npu/fuse_all.py) and [fuse_video.py](npu/fuse_video.py), set `MODEL_PATH`, `IR_PATH`, `VIS_PATH` and `OUT_DIR`. Use synchronized videos and separate output directories for each run.
- From `npu/`, run `python fuse_all.py` for inference on every frame. Run `python fuse_video.py` for the keyframe example. Set `INTERVAL` explicitly before running it. Its default is 10.
- Both examples resize frames to 256 × 256, scale and clip fused luminance, and restore visible chroma. The video example times a sequential loop including frame reads and image writes. Its FPS is specific to that loop.
- To compare frame folders, configure `INTERP_DIR`, `REAL_DIR` and `INTERVAL` in [compare_chazhen.py](npu/compare_chazhen.py). This script also uses PyTorch, scikit-image and LPIPS.

For cross-platform output comparisons, use identical paired input tensors and compare single-channel outputs at the same stage, before any display-specific normalization or color reconstruction.

## Training configuration

[trainIR.py](gpu/trainIR.py) uses CUDA, Adam, an initial learning rate of 0.001, cosine annealing, 30 epochs and seed 2023. [Color.py](gpu/loader/Color.py) defaults to batches of four 128 × 128 pairs. Edit the actual `ir_path` and `vis_path` assignments for training and evaluation. Verify pair ordering and keep training and test data disjoint. Set the checkpoint output directory in `trainIR.py`.

Training also requires torchvision, Pillow, Kornia, tqdm, TensorBoard and wandb. The training script imports [gpu/logger.py](gpu/logger.py) providing `save_checkpoint(model, epoch, batch_idx, args)`. It saves the model state dictionary in the configured checkpoint directory. It is not needed for pretrained inference.
