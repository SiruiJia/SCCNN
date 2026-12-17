import torch
import torch.nn as nn
import torch.nn.functional as F

class Fusionloss(nn.Module):
    def __init__(self):
        super(Fusionloss, self).__init__()
        self.sobelconv = Sobelxy()

    def forward(self, image_vis, image_ir, generate_img):  # generate_img 是融合图像
        # 计算可见光图像和红外图像逐像素的最大值
        x_in_max = torch.max(image_vis,image_ir)
        # 计算最大值和融合图像之间的L1损失，评估内容一致性
        loss_in = F.l1_loss(x_in_max,generate_img)
        #计算最大值和融合图像的mse损失
        loss_pixel = F.mse_loss(image_vis, generate_img) + F.mse_loss(image_ir, generate_img)
        # 计算可见光图像、红外图像的梯度
        vis_grad = self.sobelconv(image_vis)
        ir_grad = self.sobelconv(image_ir)
        # 计算融合图像的梯度
        generate_img_grad = self.sobelconv(generate_img)
        # 取可见光图像、红外图像梯度的最大值
        x_grad_joint = torch.max(vis_grad, ir_grad)
        # 计算源图像梯度最大值和融合图像梯度之间的L1损失，评估梯度信息的一致性
        loss_grad = F.l1_loss(x_grad_joint, generate_img_grad)

        loss_content = loss_in + (80*loss_grad) + loss_pixel
        return loss_content, loss_in, loss_grad, loss_pixel


class Sobelxy(nn.Module):
    def __init__(self):
        super(Sobelxy, self).__init__()
        kernelx = [[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]]
        kernely = [[1, 2, 1],
                   [0, 0, 0],
                   [-1, -2, -1]]

        # 创建一个单通道卷积核
        kernelx = torch.FloatTensor(kernelx).unsqueeze(0).unsqueeze(0)
        kernely = torch.FloatTensor(kernely).unsqueeze(0).unsqueeze(0)

        self.single_channel_weightx = nn.Parameter(data=kernelx, requires_grad=False).cuda()
        self.single_channel_weighty = nn.Parameter(data=kernely, requires_grad=False).cuda()

        # 复制卷积核以适应 RGB 的三个通道
        kernelx_3_channel = kernelx.repeat(3, 1, 1, 1)
        kernely_3_channel = kernely.repeat(3, 1, 1, 1)

        self.three_channel_weightx = nn.Parameter(data=kernelx_3_channel, requires_grad=False).cuda()
        self.three_channel_weighty = nn.Parameter(data=kernely_3_channel, requires_grad=False).cuda()

    def forward(self, x):
        # 检查输入数据的通道数
        num_channels = x.shape[1]

        # 根据通道数选择卷积核和分组
        if num_channels == 1:
            weightx = self.single_channel_weightx
            weighty = self.single_channel_weighty
            groups = 1
        elif num_channels == 3:
            weightx = self.three_channel_weightx
            weighty = self.three_channel_weighty
            groups = 3
        else:
            raise ValueError("Unsupported channel number: {}. Only 1 or 3 channels are supported.".format(num_channels))

        sobelx = F.conv2d(x, weightx, padding=1, groups=groups)
        sobely = F.conv2d(x, weighty, padding=1, groups=groups)
        return torch.abs(sobelx) + torch.abs(sobely)

def cc(img1, img2):
    eps = torch.finfo(torch.float32).eps
    """Correlation coefficient for (N, C, H, W) image; torch.float32 [0.,1.]."""
    N, C, _, _ = img1.shape
    img1 = img1.reshape(N, C, -1)
    img2 = img2.reshape(N, C, -1)
    img1 = img1 - img1.mean(dim=-1, keepdim=True)
    img2 = img2 - img2.mean(dim=-1, keepdim=True)
    cc = torch.sum(img1 * img2, dim=-1) / (eps + torch.sqrt(torch.sum(img1 **
                                                                      2, dim=-1)) * torch.sqrt(torch.sum(img2**2, dim=-1)))
    cc = torch.clamp(cc, -1., 1.)
    return cc.mean()

if __name__ == '__main__':
    pass