import os
import torch

def save_checkpoint(model, epoch, batch_idx, args):
    """
    保存模型的状态字典到指定目录。
    参数:
        model: 要保存的模型
        epoch: 当前 epoch 编号
        batch_idx: 当前 batch 编号（此处为最后一个 batch 的索引）
        args: 命令行参数，包含 save_model_dir 等
    返回:
        save_path: 保存文件的完整路径
    """
    # 确保保存目录存在
    os.makedirs(args.save_model_dir, exist_ok=True)
    
    # 构造文件名，包含 epoch 和 batch_idx
    filename = f"model_epoch_{epoch}_batch_{batch_idx}.pth"
    save_path = os.path.join(args.save_model_dir, filename)
    
    # 保存模型的状态字典
    torch.save(model.state_dict(), save_path)
    
    return save_path