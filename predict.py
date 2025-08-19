import os
import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from data import test_dataloader, valid_dataloader
from utils import Adder
from tqdm import tqdm
import argparse
import time

def normalize_to_16bit(image):
    """将图像归一化到 [0, 65535] 范围"""
    min_val = np.min(image)
    max_val = np.max(image)
    return ((image - min_val) / (max_val - min_val) * 65535).astype(np.uint16)


def apply_windowing(image, window_center, window_width):
    """应用窗位设置"""
    lower_bound = window_center - window_width / 2
    upper_bound = window_center + window_width / 2
    image_clipped = np.clip(image, lower_bound, upper_bound)
    return ((image_clipped - lower_bound) / (upper_bound - lower_bound) * 65535).astype(np.uint16)


def calculate_psnr(gt_image, recon_image):
    """计算 PSNR（16 位灰度图像）"""
    return psnr(gt_image, recon_image, data_range=65535)


def calculate_ssim(gt_image, recon_image):
    """计算 SSIM（16 位灰度图像）"""
    return ssim(gt_image, recon_image, data_range=65535)



# def calculate_rmse(gt_image, recon_image):
#     """计算 RMSE（16 位灰度图像）"""
#     return np.sqrt(np.mean((gt_image.astype(np.float32) - recon_image.astype(np.float32)) ** 2))
#

def calculate_rmse(gt_image, recon_image):
    """计算 RMSE 并归一化到 [0, 1] 范围"""
    rmse_value = np.sqrt(np.mean((gt_image.astype(np.float32) - recon_image.astype(np.float32)) ** 2))
    return rmse_value / 65535  # 归一化到 [0, 1]



def save_difference_map(gt_img, recon_img, diff_folder, filename):
    """
    保存差值图（16 位灰度图）。

    参数：
        gt_img (np.ndarray): 真实清晰图像。
        recon_img (np.ndarray): 重建图像。
        diff_folder (str): 差值图保存文件夹路径。
        filename (str): 文件名。
    """
    # 计算绝对差值图
    diff_img = np.abs(gt_img.astype(np.float32) - recon_img.astype(np.float32))

    # 归一化差值图到 [0, 65535] 范围以便保存为 16 位图像
    diff_img_normalized = cv2.normalize(diff_img, None, 0, 65535, cv2.NORM_MINMAX).astype(np.uint16)

    # 保存差值图
    diff_path = os.path.join(diff_folder, filename)
    cv2.imwrite(diff_path, diff_img_normalized)


def save_result_image(pred_img, result_folder, filename):
    """
    保存预测结果图（16 位灰度图）。

    参数：
        pred_img (torch.Tensor): 预测图像（范围 [0, 1]）。
        result_folder (str): 结果图保存文件夹路径。
        filename (str): 文件名。
    """
    # 将预测图像转换为 NumPy 格式并保存为 16 位灰度图像
    pred_numpy = (pred_img.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 65535).astype(np.uint16)
    result_path = os.path.join(result_folder, filename)
    cv2.imwrite(result_path, pred_numpy)


def _eval(args):
    # 设置设备
    if args.gpu_id >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu_id}")
        print(f"Using GPU {args.gpu_id}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # 加载模型权重
    state_dict = torch.load(args.test_model, map_location=device, weights_only=False)
    model = args.model  # 使用传入的模型实例
    model.load_state_dict(state_dict['model'])
    model.to(device)

    # 数据加载器
    # dataloader = test_dataloader(args.data_dir, batch_size=1, num_workers=0)  # 训练时候的评估用的是test
    dataloader = valid_dataloader(args.data_dir, batch_size=1, num_workers=0)  # 减小 batch_size

    # 清空 GPU 缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 初始化工具类
    psnr_adder = Adder()  # 用于累积 PSNR 值
    ssim_adder = Adder()  # 用于累积 SSIM 值
    rmse_adder = Adder()  # 用于累积 RMSE 值
    time_adder = Adder()  # 用于累积推理时间

    # 模型评估模式
    model.eval()

    with torch.no_grad():
        # 创建保存目录
        diff_folder = os.path.join(args.result_dir, "difference_maps")
        result_folder = os.path.join(args.result_dir, "result_images")
        os.makedirs(diff_folder, exist_ok=True)
        os.makedirs(result_folder, exist_ok=True)

        # 主评估流程
        for iter_idx, data in enumerate(tqdm(dataloader, desc="Processing", unit="image")):
            input_img, label_img, name = data
            input_img = input_img.to(device)
            label_img = label_img.to(device)

            # 推理并计时
            tm = time.time()
            try:
                from torch.amp import autocast  # 使用新的 AMP API
                with autocast(device_type='cuda'):  # 启用混合精度推理
                    pred = model(input_img)
            except RuntimeError as e:
                print(f"Inference failed: {e}")
                torch.cuda.empty_cache()
                continue
            elapsed = time.time() - tm
            time_adder(elapsed)  # 累积推理时间

            # 处理多尺度输出
            pred = pred[2] if isinstance(pred, list) else pred  # 如果是多尺度输出，只保留最终输出
            pred_clip = torch.clamp(pred, 0, 1)  # 将预测值裁剪到 [0, 1]

            # 转换为 NumPy 格式
            pred_numpy = (pred_clip.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 65535).astype(np.uint16)
            label_numpy = (label_img.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 65535).astype(np.uint16)

            # 确保图像是 16 位灰度图
            pred_numpy = pred_numpy.squeeze(-1)  # 移除通道维度
            label_numpy = label_numpy.squeeze(-1)

            # 统一动态范围
            pred_numpy = normalize_to_16bit(pred_numpy)
            label_numpy = normalize_to_16bit(label_numpy)

            # 计算指标
            current_psnr = calculate_psnr(label_numpy, pred_numpy)
            current_ssim = calculate_ssim(label_numpy, pred_numpy)
            current_rmse = calculate_rmse(label_numpy, pred_numpy)

            # 累积指标
            psnr_adder(current_psnr)
            ssim_adder(current_ssim)
            rmse_adder(current_rmse)

            # 保存差值图
            save_difference_map(label_numpy, pred_numpy, diff_folder, name[0])

            # 保存预测结果图
            save_result_image(pred_clip, result_folder, name[0])

        # 打印最终结果
        print('==========================================================')
        print(f"The average PSNR is {psnr_adder.average():.2f} dB")
        print(f"The average SSIM is {ssim_adder.average():.4f}")
        print(f"The average RMSE is {rmse_adder.average():.4f}")
        print(f"Average inference time: {time_adder.average():.4f} s")


if __name__ == "__main__":
    # 参数解析
    parser = argparse.ArgumentParser(description="Model Evaluation Script")################  Best.pth model_1200.pth model_1500.pth model_3000.pth
    parser.add_argument("--test_model", type=str, default=r'D:\A_Python\Hy-SAN\output100_ours\model\Best.pth',
                        help="Path to the trained model checkpoint")
    parser.add_argument("--data_dir", type=str, default=r'D:\A_Python\mimounet_16\DataSet\my_data100_16',help="Path to the test dataset")
    parser.add_argument("--result_dir", type=str, default="./results",
                        help="Directory to save predicted images and difference maps")
    parser.add_argument("--save_image", type=bool, default=True, choices=[True, False], help="Save predicted images")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use (-1 for CPU)") # -1（表示使用 CPU）
    parser.add_argument("--model", type=str, default="Hy_SAN", help="Model class to use (e.g., Hy_SAN)")

    args = parser.parse_args()

    # 创建结果保存目录
    if not os.path.exists(args.result_dir):
        os.makedirs(args.result_dir)

    # 初始化模型
    from models.Hy_SAN import Hy_SAN  # 导入模型

    args.model = Hy_SAN()

    # 开始评估
    _eval(args)