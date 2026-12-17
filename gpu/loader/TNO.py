from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import utils,os
import argparse
from PIL import Image

parser = argparse.ArgumentParser(description='TNO')
parser.add_argument('-Height', default='270', type=int)
parser.add_argument('-Width', default='360', type=int)
parser.add_argument('-bs', '--batch_size', default=4, type=int, help='number of batch size')
args = parser.parse_args()

class TNO(Dataset):
    def __init__(self, base_imgs_path, pattern, infrared_transform=None, visible_transform=None):
        super(TNO, self).__init__()
        # assert pattern in ['train', 'val', 'test'], 'pattern must be "train"|"test"|"val"'
        if pattern == 'train':
            ir_path = f'{base_imgs_path}/train/train_data/IR/'
            vis_path = f'{base_imgs_path}/train/train_data/VIS/'
            # ir_path = f'{base_imgs_path}/test/TNO/45ir/'
            # vis_path = f'{base_imgs_path}/test/TNO/45vis/'
            self.pattern = pattern
        else:
            ir_path = f'{base_imgs_path}/test/TNO/IR/'
            vis_path = f'{base_imgs_path}/test/TNO/VIS/'
            self.pattern = pattern

        self.infrared_images = utils.list_images(ir_path)  # 直接使用文件路径列表
        self.visible_images = utils.list_images(vis_path)  # 直接使用文件路径列表
        self.infrared_transform_train = infrared_transform_train
        self.visible_transform_train = visible_transform_train
        self.infrared_transform_test = infrared_transform_test
        self.visible_transform_test = visible_transform_test
        self.img_names = [os.path.basename(img_path) for img_path in self.infrared_images]

    def __len__(self):
        return min(len(self.infrared_images), len(self.visible_images))

    def __getitem__(self, idx):
        infrared_img = Image.open(self.infrared_images[idx]).convert('L')
        visible_img = Image.open(self.visible_images[idx]).convert('L')
        if self.pattern == 'train':
            if self.infrared_transform_train:
                infrared_img = self.infrared_transform_train(infrared_img)
            if self.visible_transform_train:
                visible_img = self.visible_transform_train(visible_img)
            return infrared_img, visible_img
        else:
            if self.infrared_transform_test:
                infrared_img = self.infrared_transform_test(infrared_img)
            if self.visible_transform_test:
                visible_img = self.visible_transform_test(visible_img)
            return infrared_img, visible_img, self.img_names[idx]

# 获取红外图像和可见光图像的基础路径
base_imgs_path = r'F:\JIA\dataset\color'

# 为两个数据集定义transforms
infrared_transform_train = transforms.Compose([
    transforms.ToTensor(),
])

visible_transform_train = transforms.Compose([
    transforms.ToTensor(),
])
infrared_transform_test = transforms.Compose([
    transforms.Resize((args.Height,args.Width)),
    transforms.ToTensor(),
])

visible_transform_test = transforms.Compose([
    transforms.Resize((args.Height,args.Width)),
    transforms.ToTensor(),
])

train_dataset = TNO(base_imgs_path=base_imgs_path, pattern='train',
                    infrared_transform=infrared_transform_train, visible_transform=visible_transform_train)
test_dataset = TNO(base_imgs_path=base_imgs_path, pattern='test',
                   infrared_transform=infrared_transform_test, visible_transform=visible_transform_test)
val_dataset = TNO(base_imgs_path=base_imgs_path, pattern='val',
                  infrared_transform=infrared_transform_test, visible_transform=visible_transform_test)

# 创建DataLoader
train_loader_TNO = DataLoader(train_dataset, args.batch_size, shuffle=True)
test_loader_TNO = DataLoader(test_dataset, args.batch_size)
val_loader_TNO = DataLoader(val_dataset, args.batch_size, shuffle=True)