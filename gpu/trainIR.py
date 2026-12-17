import argparse
import os, time
import os
import random
from logger import *
import torch.optim as optim
# from spikingjelly.clock_driven import functional
from tqdm import trange
from torch.utils.tensorboard import SummaryWriter
from fusionet_sccnn import *
# from WO_PCNN import *
#from loader.TNO import train_loader_TNO
from loader.Color import train_loader_Color
from kornia.losses import SSIMLoss
from loss import *
import wandb


parser = argparse.ArgumentParser(description='SCCNN-Fusion')
parser.add_argument('-epochs', default=30, type=int, help='number of training epochs')
# parser.add_argument('-T', default=8, type=int, help='inference time-steps')
parser.add_argument('-save_model_dir', default=r"C:\Users\33635\Desktop\exp\ablation\exp\model", type=str,help='out dir')  # 默认目录 E:/models/数据集/实验相关变量/
# parser.add_argument('-save_loss_dir', default='F:\JIA\dpcnn-fusion\loss', type=str, help='save loss data')
parser.add_argument('-model', default='pcnn', type=str, help='model to run')
parser.add_argument('-seed', default=2023, type=int, help='seed')
parser.add_argument('-log_interval', default=20, type=int, help='number of save after trainning')
parser.add_argument('-resume', type=str, help='resume from checkpoint')  # 无default，需要时手动输入，模型位于E:/models/sg/checkpoint_latest.pth
parser.add_argument('-ssim_weight', nargs='+', default=10, type=int, choices=[1, 10, 100, 1000, 10000],
                    help='ssim_weight在total_loss中计算时的权值')
parser.add_argument('-ssim_path', default='1e1', type=str, choices=['1e0', '1e1', '1e2', '1e3', '1e4'], help='...')
args = parser.parse_args()



def train(i, device, model, train_loader, optimizer, args):  # args传播参数。若训练过程跟参数相关，就需要传进来。
    load_path = r"C:\Users\33635\Desktop\model_epoch_18_batch_5767.pth" # 设置预训练模型的加载路径
    if i > 0:
        model.load_state_dict(torch.load(load_path))
    model.cuda()
    model.train()

    # loss
    criteria_fusion = Fusionloss()
    #ssim = MS_SSIMLoss(window_size=11, reduction='none')
    ssim = SSIMLoss(window_size=11,reduction='none')
    ssim.cuda()
    Loss_content = []
    Loss_ssim = []
    Loss_all = []
    all_content_loss = 0.
    all_ssim_loss = 0
    #初始化wandb
    wandb.init(project='sccnn')

    print(f'Start training.....\n')
    for epoch in range(args.epochs):
        tbar = trange(len(train_loader), desc=f'Epoch {epoch}')
        for batch_idx, (infrared_imgs, visible_imgs) in enumerate(train_loader):
            tbar.update(1)  # 更新进度条，参数 1 表示每次调用增加一个单位
            infrared_imgs, visible_imgs = infrared_imgs.to(device), visible_imgs.to(device)
            optimizer.zero_grad()  # 清空梯度
            total_batches = len(train_loader)  # total_batches = total batch_idx
            #print(visible_imgs.shape) [4,1,120,120]

            outputs = model(infrared_imgs, visible_imgs)

            # 计算内容损失
            loss_content, loss_in, loss_grad, loss_pixel = criteria_fusion(visible_imgs, infrared_imgs, outputs)
            content_loss_value = loss_content
            # 计算结构损失
            #l_ir = 1 - ssim(outputs, infrared_imgs)
           # l_vi = 1 - ssim(outputs, visible_imgs)
            l_ir =  ssim(outputs, infrared_imgs)
            l_vi = ssim(outputs, visible_imgs)
            #w1= 0.55 + 0.55 * (infrared_imgs - visible_imgs),
            #w2=0.45 + 0.45 * (visible_imgs - infrared_imgs)
            #w1=torch.clamp(w1[0],min=0.6,max=0.7)
            #w2=torch.clamp(w2[0],min=0.3,max=0.4)
            w1,w2= 0.5 + 0.5 * (infrared_imgs - visible_imgs),0.5 + 0.5 * ( visible_imgs-infrared_imgs )
            l_src = w1 * l_ir + w2 * l_vi
            ssim_loss = l_src.mean()
            ssim_loss_value = args.ssim_weight * ssim_loss
            # 总损失
            total_loss = content_loss_value + ssim_loss_value
            # 反向传播
            total_loss.backward()
            # 更新权重
            optimizer.step()

            # if (batch_idx) % (20 * args.log_interval) == 0:
            if (batch_idx + 1) == len(train_loader):
                # tbar.set_description(f'Epoch {epoch}, Batch {batch_idx + 1}/{len(train_loader)}')
                tbar.set_description(f'Epoch {epoch}')

                mesg = ' , '.join(
                    [
                        # 'time: {}',
                        'loss_in: {loss_in:.4f}',
                        'loss_grad: {loss_grad:.4f}',
                        'loss_pixel: {loss_pixel:.4f}',
                        'content_loss: {content_loss:.4f}',
                        'ssim_loss: {ssim_loss:.4f}',
                        'total_loss: {total_loss:.4f}',
                    ]
                ).format(
                    # time.ctime(),
                    loss_in=loss_in.item(),
                    loss_grad=loss_grad.item(),
                    loss_pixel=loss_pixel.item(),
                    content_loss=content_loss_value,
                    ssim_loss=ssim_loss_value,
                    # total_loss=content_loss_value
                    total_loss = content_loss_value + ssim_loss_value

                )

                tbar.set_postfix_str(mesg)
                # 向wandb记录多个损失指标
                wandb.log({
                    "Loss_intensity": loss_in.item(),
                    "Loss_gradient": loss_grad.item(),
                    "Loss_Pixel": loss_pixel.item(),
                    "Content Loss": content_loss_value,
                    "SSIM Loss": ssim_loss_value,
                    "Total Loss": total_loss
                })

            # if (batch_idx + 1) % (150 * args.log_interval) == 0 or (batch_idx + 1) == len(train_loader):
            if (batch_idx + 1) == len(train_loader):
                # save model
                model.eval()
                model.cpu()
                loss_data = {'content': Loss_content, 'ssim': Loss_ssim, 'total': Loss_all}
                save_path = save_checkpoint(model, epoch, batch_idx, args)
                model.train()
                model.cuda()
                tbar.set_description(f"\nCheckpoint, trained model saved at {save_path}")

        scheduler.step() #更新学习率
    wandb.finish()



if __name__ == '__main__':
    # 设置torch种子以及使cuda运算固定
    random.seed(args.seed)
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    # 实例化模型
    # model = IRFusionNet(args.T)
    model = IRFusionNet()
    # 放入GPU中
    model.to(device)
    # 实例化优化器
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    # 学习率调度器，实现余弦退火调度策略
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 0  # 用于断点继练

    # 保存路径e:/models+以数据集区分。再根据不同的实验变量命名，一个实验对应一个文件夹。
    # 例如测准确率则对比baseline、nonlinking pcnn、pcnn。最后会有pt文件和log。
    out_dir = os.path.join(args.save_model_dir, f'model_{args.model}')

    # 断点续训练
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cuda')

        # 由于有两个模型，确保检查点中有这两个模型的状态
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch'] + 1

    # tensorboard写训练log，用文件后缀区别，不用单独的文件夹。
    writer = SummaryWriter(args.save_model_dir, purge_step=start_epoch)  # 此命令运行后，就会生成event文件
    # 调用train函数进行训练
    i = 0 # 通过参数i设置是否加载预训练模型
    train(i, device, model, train_loader_Color, optimizer,args)

    # 构造需要保存的变量。
    checkpoint = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'epoch': args.epochs,
    }
