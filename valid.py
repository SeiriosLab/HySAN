import os
import torch
from torchvision.transforms import functional as F
from data import test_dataloader
from utils import Adder
from skimage.metrics import peak_signal_noise_ratio
import torchvision
from torch.amp import autocast  # 使用新的 AMP API

def _valid(model, args, epoch):
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    # 数据加载器
    dataloader = test_dataloader(args.data_dir, batch_size=1, num_workers=0)

    # 初始化 PSNR 累加器
    psnr_adder = Adder()

    # 创建保存图像的目录
    # save_dir = os.path.join(args.save_path, str(epoch))
    # os.makedirs(save_dir, exist_ok=True)

    with torch.no_grad():
        print('Start Evaluation')

        for idx, data in enumerate(dataloader):
            input_img, label_img, name = data
            input_img = input_img.to(device)
            label_img = label_img.cpu()  # 将标签图像移到 CPU 上以节省 GPU 显存

            try:
                with autocast(device_type='cuda'):  # 启用混合精度推理
                    # 模型推理
                    pred = model(input_img)

                    # 如果是多尺度输出，只保留最终输出
                    pred = pred[2] if isinstance(pred, list) else pred
                    pred_clip = torch.clamp(pred, 0, 1)  # 将预测值裁剪到 [0, 1]

                # 转换为 NumPy 格式
                pred_numpy = pred_clip.squeeze(0).cpu().numpy().transpose(1, 2, 0)
                label_numpy = label_img.squeeze(0).cpu().numpy().transpose(1, 2, 0)

                # 计算 PSNR
                psnr = peak_signal_noise_ratio(pred_numpy, label_numpy, data_range=1)
                psnr_adder(psnr)

                # 打印进度
                print(f'\rProcessing {idx + 1}/{len(dataloader)}', end=' ')

                # 保存预测图像
                # save_path = os.path.join(save_dir, name[0])  # 使用文件名保存图像
                # pred_clip_save = (pred_clip * 255).squeeze(0).cpu().clamp(0, 255).byte()  # 转换为 [0, 255] 的格式
                # torchvision.utils.save_image(pred_clip_save.float() / 255, save_path)

            except RuntimeError as e:
                print(f"\nValidation failed for image {name[0]}: {e}")
                torch.cuda.empty_cache()  # 清理显存后继续处理下一个样本
            finally:
                # 清理显存
                if 'input_img' in locals():
                    del input_img
                if 'label_img' in locals():
                    del label_img
                if 'pred' in locals():
                    del pred
                if 'pred_clip' in locals():
                    del pred_clip
                torch.cuda.empty_cache()
    print('\nEvaluation Completed.')

    # 切回训练模式
    model.train()

    return psnr_adder.average()