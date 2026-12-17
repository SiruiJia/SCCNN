import os
import glob
import numpy as np
import cv2
import torch
from fusionet_sccnn import IRFusionNet  # 请确保 fusionet.py 在路径中，并包含 PCNNLayer 等依赖

# -------------------- 1️⃣ 设置运行设备 --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# -------------------- 2️⃣ 加载模型 --------------------
model = IRFusionNet().to(device)
ckpt_path = r"C:\Users\33635\Desktop\exp\ablation\exp\model\exp.pth"

# 加载权重（支持直接 state_dict 或包含额外键的字典）
checkpoint = torch.load(ckpt_path, map_location=device)
if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
    model.load_state_dict(checkpoint['state_dict'])
elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
    model.load_state_dict(checkpoint['model_state_dict'])
else:
    model.load_state_dict(checkpoint)
model.eval()
print("✅ 模型加载成功！")

# -------------------- 3️⃣ 图片读取函数 --------------------
def load_image(path, gray=True):
    """
    读取图片，归一化到 [0,1]，返回 torch.Tensor 形状 (1,1,H,W)
    """
    if gray:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 若需彩色
    if img is None:
        raise FileNotFoundError(f"图片未找到: {path}")
    img = img.astype(np.float32) / 255.0          # [0,1]
    img = np.expand_dims(img, axis=0)             # [1,H,W] (单通道)
    img = np.expand_dims(img, axis=0)             # [1,1,H,W]
    return torch.from_numpy(img).to(device)

# -------------------- 4️⃣ 批量处理文件夹 --------------------
ir_dir = r"C:\Users\33635\Desktop\DWPCNNFusion\DWPCNNFusion\data\test_data\MSRS\ir"
vi_dir = r"C:\Users\33635\Desktop\DWPCNNFusion\DWPCNNFusion\data\test_data\MSRS\vi"
save_dir = r"C:\Users\33635\Desktop\exp\ablation\exp\MSRS"
os.makedirs(save_dir, exist_ok=True)

# 获取文件列表（支持常见图片格式）
ir_files = sorted(glob.glob(os.path.join(ir_dir, "*.*")))
vi_files = sorted(glob.glob(os.path.join(vi_dir, "*.*")))

# 过滤出图片格式
valid_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
ir_files = [f for f in ir_files if f.lower().endswith(valid_ext)]
vi_files = [f for f in vi_files if f.lower().endswith(valid_ext)]

if len(ir_files) != len(vi_files):
    print(f"警告：IR 文件夹图片数 {len(ir_files)}，VI 文件夹图片数 {len(vi_files)}，将按排序配对。")
min_len = min(len(ir_files), len(vi_files))
ir_files = ir_files[:min_len]
vi_files = vi_files[:min_len]

# -------------------- 5️⃣ 批量推理 --------------------
with torch.no_grad():
    for ir_path, vi_path in zip(ir_files, vi_files):
        infrared_img = load_image(ir_path)
        visible_img = load_image(vi_path)

        # 模型推理
        output = model(infrared_img, visible_img)          # shape: (1,1,H,W)
        output_np = output.squeeze().cpu().numpy()         # (H,W)

        # ✅ 自动归一化并保存为 uint8
        out_min = output_np.min()
        out_max = output_np.max()
        output_norm = (output_np - out_min) / (out_max - out_min + 1e-8)  # [0,1]
        output_uint8 = (output_norm * 255).astype(np.uint8)

        base_name = os.path.basename(ir_path)
        save_path = os.path.join(save_dir, f"fused_{base_name}")
        cv2.imwrite(save_path, output_uint8)
        print(f"✅ 保存融合图: {save_path}")

        # 可选：打印调试信息
        print(f"IR: {infrared_img.shape}, min={infrared_img.min():.3f}, max={infrared_img.max():.3f}")
        print(f"VI: {visible_img.shape}, min={visible_img.min():.3f}, max={visible_img.max():.3f}")
        print(f"Output: min={out_min:.3f}, max={out_max:.3f}, mean={np.mean(output_np):.3f}")

print("所有图片融合完成！")