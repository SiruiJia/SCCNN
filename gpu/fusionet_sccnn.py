# 验证融合-vggres
import torch
from sccnn import *
import numpy as np
import torch.nn.functional as F
class Conv1(nn.Module):
    """1X1卷积"""
    def __init__(self, in_channels, out_channels, kernel_size=1, padding=0, stride=1,dilation=1, groups=1 ):
        super(Conv1, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=groups, bias=False)

    def forward(self, x):
        return self.conv(x)

class ConvLeakyReluLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvLeakyReluLayer, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
    def forward(self, x):
        out = self.conv(x)
        # out = self.bn(out)
        return F.leaky_relu(out, negative_slope=0.2)

class ConvTanh2dLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvTanh2dLayer, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
    def forward(self, x):
        out = self.conv(x)
        # out = self.bn(out)
        return torch.tanh(out)/2 + 0.5 #Tanh输出范围是[-1,1]，/2+0.5将输出调整到[0,1]

class ConvPCNNLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvPCNNLayer, self).__init__()
        """3x3卷积 conv+PCNN"""
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False)
        # self.bn = nn.BatchNorm2d(out_channels)
        """tebn"""
        #self.tebn_layer = TEBNLayer(in_plane=in_channels,out_plane=out_channels)
        self.pcnn = SCCNNLayer(out_plane=out_channels)

    def forward(self, x):
        out = self.conv(x)
        # out = self.bn(out)
        #out = self.tebn_layer(x)
        out = self.pcnn(out)
        return out

class Sobelxy(nn.Module):
    def __init__(self, channels, kernel_size=3, padding=1, stride=1, dilation=1, groups=1):
        super(Sobelxy, self).__init__()
        sobel_filter = np.array([[1, 0, -1],
                                 [2, 0, -2],
                                 [1, 0, -1]])
        self.convx=nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=channels,bias=False)
        self.convx.weight.data.copy_(torch.from_numpy(sobel_filter))
        self.convy=nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=channels,bias=False)
        self.convy.weight.data.copy_(torch.from_numpy(sobel_filter.T))
    def forward(self, x):
        sobelx = self.convx(x)
        sobely = self.convy(x)
        x=torch.abs(sobelx) + torch.abs(sobely)
        return x

class DensConv2d(nn.Module):
    """
    convolution + PCNN  密集连接层
    """
    def __init__(self, in_channels, out_channels):
        super(DensConv2d, self).__init__()
        self.conv_layer = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.pcnn = SCCNNLayer(out_plane=out_channels)

    def forward(self, x):
        out = self.conv_layer(x)
        out = self.pcnn(out)
        out = torch.cat([x, out], dim=1)
        return out


class DenseBlock(nn.Module):
    def __init__(self, in_channels):
        super(DenseBlock, self).__init__()
        out_channels_def = 16
        densblock = []
        densblock += [DensConv2d(in_channels, out_channels_def), #16-16, cat=32
                      DensConv2d(in_channels+out_channels_def, out_channels_def),#32-16, cat=48
                      DensConv2d(in_channels+out_channels_def*2, out_channels_def), #48-16, cat=64
                      ]
        self.denseblock = nn.Sequential(*densblock) #将一个列表转换成顺序模块，*号是解包操作符

    def forward(self, x):
        out = self.denseblock(x)
        return out

class Res_DenseBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Res_DenseBlock, self).__init__()
        self.dense = DenseBlock(in_channels) #16,64
        # self.conv_down = Conv1(4*in_channels, out_channels)
        self.sobelconv = Sobelxy(in_channels)
        self.conv_up = Conv1(in_channels, out_channels) #16-64
        self.pcnn = SCCNNLayer(out_plane=out_channels)

    def forward(self, x):
        x1 = self.dense(x)  #64
        # x1 = self.conv_down(x1)
        x2 = self.sobelconv(x)
        x2 = self.conv_up(x2)
        # spike_rates, feature_maps = self.pcnn_1(x1 + x2)
        return self.pcnn(x1 + x2)
        # return spike_rates, feature_maps

class IRFusionNet(nn.Module):
    def __init__(self):
        super(IRFusionNet, self).__init__()
        nb_filter = [16, 32, 48, 64, 128]
        input_ch = output_ch = 1
        # encoder
        self.s_features = ConvPCNNLayer(input_ch, nb_filter[0]) #1,16
        self.inf_rdb1 = Res_DenseBlock(nb_filter[0], nb_filter[3]) #16,64
        # self.inf_rdb2 = Res_DenseBlock(IR_ch[1], IR_ch[2])
        self.vis_rdb1 = Res_DenseBlock(nb_filter[0], nb_filter[3])#16,64
        # self.vis_rdb2 = Res_DenseBlock(VIS_ch[1], VIS_ch[2])
        #decoder
        self.recons4 = ConvLeakyReluLayer(in_channels=nb_filter[4], out_channels=nb_filter[3])
        self.recons3 = ConvLeakyReluLayer(in_channels=nb_filter[3], out_channels=nb_filter[1])
        self.recons2 = ConvLeakyReluLayer(in_channels=nb_filter[1], out_channels=nb_filter[0])
        self.recons1 = ConvTanh2dLayer(in_channels=nb_filter[0], out_channels=output_ch)



    def forward(self, x1, x2):
        # print(x1)
        # print("xxxxxxxxxx")
        # 特征提取
        # ir_features = self.s_features(x1)  # 4,16,120,120
        ir_features = self.s_features(x1)
        # print(ir_features)
        # print("***********")
        vis_features = self.s_features(x2)
        # print(vis_features.shape)
        # # 通过深层特征提取模块
        ir_dfea1 = self.inf_rdb1(ir_features)
        # # ir_dfea2 = self.inf_rdb2(ir_dfea1)
        vis_dfea1 = self.vis_rdb1(vis_features)
        # vis_dfea2 = self.vis_rdb2(vis_dfea1)
        # 重构图像
        x = self.recons4(torch.cat((ir_dfea1, vis_dfea1), dim=1)) #64+64,cat:128 ->64
        x = self.recons3(x) #64->32
        x = self.recons2(x) #32->16
        x = self.recons1(x) #16_1
        return x

