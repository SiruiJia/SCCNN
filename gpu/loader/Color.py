from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import os
from .utils import list_images
from .utils import RGB2YCrCb
import argparse
from PIL import Image

parser = argparse.ArgumentParser(description='Color')
parser.add_argument('-Height', default='128', type=int)
parser.add_argument('-Width', default='128', type=int)
parser.add_argument('-bs', '--batch_size', default=4, type=int, help='number of batch size')
args = parser.parse_args()


class Color(Dataset):
    def __init__(self, base_imgs_path, pattern, infrared_transform=None, visible_transform=None):
        super(Color, self).__init__()
        assert pattern in ['train', 'val', 'test'], 'pattern must be "train"|"test"|"val"'
        if pattern == 'train':
            ir_path = r'C:\Users\33635\Desktop\DWPCNNFusion\DWPCNNFusion\data\train_data\IR'
            vis_path = r'C:\Users\33635\Desktop\DWPCNNFusion\DWPCNNFusion\data\train_data\VIS'
            self.pattern = pattern
        else:
            ir_path = r'C:\Users\33635\Desktop\DWPCNNFusion\DWPCNNFusion\data\test_data\MSRS\ir'
            vis_path = r'C:\Users\33635\Desktop\DWPCNNFusion\DWPCNNFusion\data\test_data\MSRS\vi'
            self.pattern = pattern

        self.infrared_images = list_images(ir_path)  # 直接使用文件路径列表
        self.visible_images = list_images(vis_path)  # 直接使用文件路径列表
        self.infrared_transform_train = transform_train
        self.visible_transform_train = transform_train
        self.infrared_transform_test = transform_test
        self.visible_transform_test = transform_test
        self.img_names = [os.path.basename(img_path) for img_path in self.infrared_images]

    def __len__(self):
        return min(len(self.infrared_images), len(self.visible_images))

    def __getitem__(self, idx):
        infrared_img = self.imread(path=self.infrared_images[idx], vis_flag=False)
        visible_img = self.imread(path=self.visible_images[idx], vis_flag=True)

        # 根据模式返回不同的值
        if self.pattern == 'train':
            if self.infrared_transform_train:
                infrared_img = self.infrared_transform_train(infrared_img)
            if self.visible_transform_train:
                visible_img = self.visible_transform_train(visible_img)

            visible_img_YCbCr_1 = RGB2YCrCb(visible_img.unsqueeze(0))
            visible_img_YCbCr = visible_img_YCbCr_1.squeeze(0)  # 移除批次维度
            Y_channel = visible_img_YCbCr[0:1, :, :]  # 第一个通道是 Y
            return infrared_img, Y_channel
        else:
            if self.infrared_transform_test:
                infrared_img = self.infrared_transform_test(infrared_img)
            if self.visible_transform_test:
                visible_img = self.visible_transform_test(visible_img)

            return infrared_img, visible_img, self.img_names[idx]

    def imread(self, path, vis_flag):
        if vis_flag:  # visible images; RGB channel
            img = Image.open(path).convert('RGB')
        else:  # infrared images; single channel
            img = Image.open(path).convert('L')
        return img


# 获取红外图像和可见光图像的基础路径
base_imgs_path = r'C:\Users\33635\Desktop\DWPCNNFusion\DWPCNNFusion\data\test_data\MSRS'

# 为两个数据集定义transforms
transform_train = transforms.Compose([
    transforms.Resize((args.Height, args.Width)),  # 加入这一行来调整图像尺寸
    transforms.ToTensor()
])

transform_test = transforms.Compose([
    # transforms.Resize((480,1024)),  # 加入这一行来调整图像尺寸
    transforms.ToTensor()
])

train_dataset = Color(base_imgs_path=base_imgs_path, pattern='train',
                      infrared_transform=transform_train, visible_transform=transform_train)
test_dataset = Color(base_imgs_path=base_imgs_path, pattern='test',
                     infrared_transform=transform_test, visible_transform=transform_test)
val_dataset = Color(base_imgs_path=base_imgs_path, pattern='val',
                    infrared_transform=transform_test, visible_transform=transform_test)

# 创建DataLoader
train_loader_Color = DataLoader(train_dataset, args.batch_size, shuffle=True)
test_loader_Color = DataLoader(test_dataset, args.batch_size, shuffle=True)
val_loader_Color = DataLoader(val_dataset, args.batch_size, shuffle=True)
