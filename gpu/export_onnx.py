import torch
import onnx
from fusionet_sccnn import IRFusionNet   # 您的模型定义

# 1. 加载模型权重
model = IRFusionNet().cuda()        # 如果模型在 CPU 上训练，可改为 .cpu()
checkpoint = torch.load(r"C:\Users\33635\Desktop\exp\ablation\exp\model\exp.pth", map_location="cuda")  # 替换为实际权重路径
model.load_state_dict(checkpoint)   # 若权重是完整模型而非 state_dict，则直接 model = checkpoint
model.eval()

# 2. 固定输入尺寸（例如 1,1,256,256）
batch_size = 1
channels = 1
height = 256
width = 256
x1 = torch.randn(batch_size, channels, height, width).cuda()
x2 = torch.randn(batch_size, channels, height, width).cuda()

# 3. 导出 ONNX（禁用动态轴）
torch.onnx.export(
    model, (x1, x2), "fusion_model.onnx",
    opset_version=11,               # 推荐使用 11 或更高
    input_names=['IR', 'VIS'],
    output_names=['output'],
    dynamic_axes=None,              # 固定尺寸，不使用动态轴
    verbose=False,
)

# 4. 运行形状推断，生成包含完整形状信息的 ONNX 文件
model_onnx = onnx.load("fusion_model.onnx")
inferred = onnx.shape_inference.infer_shapes(model_onnx)
onnx.save(inferred, "fusion_model_with_shape.onnx")

print("导出完成，文件保存为 fusion_model_with_shape.onnx")