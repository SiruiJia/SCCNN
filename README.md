# SCCNN

Primary Visual Cortex-Inspired Hardware-Friendly Image Fusion System for Edge Platforms

- `gpu/` contains the PyTorch model, training and fusion scripts, data loaders, and ONNX export script.
- `gpu/model/sccnn.pth` contains the pretrained weights.
- `npu/` contains the Ascend inference and video scripts.

Extract each model ZIP in place before using the ONNX or OM files. Update the local file paths in the scripts to match your environment.
