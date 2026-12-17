import torch
import os

def RGB2YCrCb(img_tensor):
    """
    将 RGB 图像张量转换为 YCrCb 颜色空间。
    参数:
        img_tensor: torch.Tensor，形状为 (B, 3, H, W) 或 (3, H, W)，数值范围 [0, 1]
    返回:
        ycrcb: torch.Tensor，形状与输入相同，数值范围 [0, 1]
    """
    # 如果是单张图像（无 batch 维度），添加 batch 维度
    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)
        unsqueezed = True
    else:
        unsqueezed = False

    # 分离 RGB 通道
    R = img_tensor[:, 0:1, :, :]
    G = img_tensor[:, 1:2, :, :]
    B = img_tensor[:, 2:3, :, :]

    # 计算 Y 通道（亮度）
    Y = 0.299 * R + 0.587 * G + 0.114 * B

    # 计算 Cr 和 Cb 通道（范围归一化到 [0,1]）
    Cr = (R - Y) * 0.713 + 0.5   # 0.5 对应 128/255
    Cb = (B - Y) * 0.564 + 0.5

    # 拼接通道
    ycrcb = torch.cat([Y, Cr, Cb], dim=1)

    # 如果输入是单张图像，移除 batch 维度
    if unsqueezed:
        ycrcb = ycrcb.squeeze(0)

    return ycrcb


def list_images(directory):
    """
    返回指定目录下所有图像文件的完整路径列表。
    支持扩展名: .jpg, .jpeg, .png, .bmp, .tiff, .tif
    参数:
        directory: str，目录路径
    返回:
        image_paths: list of str，图像文件路径列表
    """
    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    image_paths = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if any(file.lower().endswith(ext) for ext in valid_extensions):
                image_paths.append(os.path.join(root, file))
    return image_paths