import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from collections import defaultdict
import matplotlib.pyplot as plt


def save_pseudocolor_diff_separately(diff_img, pseudo_path, colorbar_path):
    # 归一化绝对差值图
    norm_diff = np.abs(diff_img)
    norm_diff = (norm_diff - np.min(norm_diff)) / (np.max(norm_diff) - np.min(norm_diff) + 1e-6)

    # 先保存伪彩色图（不带colorbar）
    plt.figure(figsize=(6, 5))
    plt.imshow(norm_diff, cmap='jet', vmin=0, vmax=1)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(pseudo_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()

    # 单独绘制并保存 colorbar
    fig, ax = plt.subplots(figsize=(0.3, 5))  # 竖条形colorbar
    norm = plt.Normalize(vmin=0, vmax=1)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='jet'),
                 cax=ax, orientation='vertical', label='Normalized Error')
    plt.savefig(colorbar_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close()


def save_pseudocolor_diff_with_colorbar(diff_img, save_path):
    # 计算绝对误差
    norm_diff = np.abs(diff_img)

    # 归一化到 0~1 区间
    norm_diff = (norm_diff - np.min(norm_diff)) / (np.max(norm_diff) - np.min(norm_diff) + 1e-6)

    # 使用 matplotlib 显示图像并加上 colorbar
    plt.figure(figsize=(6, 5))
    im = plt.imshow(norm_diff, cmap='jet', vmin=0, vmax=1)
    plt.axis('off')  # 去掉坐标轴
    plt.colorbar(im, fraction=0.046, pad=0.04, label='Normalized Error')

    # 保存图像
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()


def save_pseudocolor_diff(diff_img, save_path):
    # 归一化差值图到 0-255 范围，取绝对值
    norm_diff = np.abs(diff_img)
    norm_diff = cv2.normalize(norm_diff, None, 0, 255, cv2.NORM_MINMAX)
    norm_diff = norm_diff.astype(np.uint8)

    # 应用伪彩色映射
    pseudocolor = cv2.applyColorMap(norm_diff, cv2.COLORMAP_JET)

    # 保存伪彩色图
    cv2.imwrite(save_path, pseudocolor)


def normalize_to_16bit(image):
    min_val = np.min(image)
    max_val = np.max(image)
    return ((image - min_val) / (max_val - min_val) * 65535).astype(np.uint16)


def calculate_psnr(gt_image, recon_image):
    return psnr(gt_image, recon_image, data_range=65535)


def calculate_ssim(gt_image, recon_image):
    return ssim(gt_image, recon_image, data_range=65535)


def calculate_rmse(gt_image, recon_image):
    # 计算标准RMSE（不归一化）
    return np.sqrt(np.mean((gt_image.astype(np.float32) - recon_image.astype(np.float32)) ** 2))


def calculate_nrmse(gt_image, recon_image):
    # 计算归一化的RMSE（NRMSE）
    rmse_value = np.sqrt(np.mean((gt_image.astype(np.float32) - recon_image.astype(np.float32)) ** 2))
    return rmse_value / 65535


def calculate_mae(gt_image, recon_image):
    # 计算标准MAE（不归一化）
    return np.mean(np.abs(gt_image.astype(np.float32) - recon_image.astype(np.float32)))


def calculate_nmae(gt_image, recon_image):
    # 计算归一化的MAE（NMAE）
    mae_value = np.mean(np.abs(gt_image.astype(np.float32) - recon_image.astype(np.float32)))
    return mae_value / 65535


def get_group_key(filename):
    return filename.split('_')[0]


def evaluate_image_folders(gt_folder, recon_folder, diff_folder):
    total_metrics = {
        "PSNR": [], "SSIM": [],
        "RMSE": [], "NRMSE": [],
        "MAE": [], "NMAE": []
    }

    group_metrics = defaultdict(lambda: {
        "PSNR": [], "SSIM": [],
        "RMSE": [], "NRMSE": [],
        "MAE": [], "NMAE": [],
        "count": 0
    })

    file_list = sorted(os.listdir(gt_folder))
    valid_extensions = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}

    os.makedirs(diff_folder, exist_ok=True)

    raw_diff_folder = os.path.join(diff_folder, "raw_diffs")
    abs_diff_folder = os.path.join(diff_folder, "sbs_diffs")
    pseudo_diff_folder = os.path.join(diff_folder, "pseudo_diffs")
    os.makedirs(raw_diff_folder, exist_ok=True)
    os.makedirs(pseudo_diff_folder, exist_ok=True)
    os.makedirs(abs_diff_folder, exist_ok=True)

    print("开始处理图像...")

    for filename in file_list:
        ext = os.path.splitext(filename)[1].lower()
        if ext not in valid_extensions:
            continue

        gt_path = os.path.join(gt_folder, filename)
        recon_path = os.path.join(recon_folder, filename)

        if not os.path.exists(recon_path):
            print(f"警告：{filename} 在重建文件夹中不存在，已跳过")
            continue

        gt_img = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
        recon_img = cv2.imread(recon_path, cv2.IMREAD_UNCHANGED)

        if gt_img is None or recon_img is None or gt_img.dtype != np.uint16 or recon_img.dtype != np.uint16:
            print(f"警告：{filename} 无法读取或不是16位图像，已跳过")
            continue

        if gt_img.shape != recon_img.shape:
            recon_img = cv2.resize(recon_img, (gt_img.shape[1], gt_img.shape[0]))

        diff_img = gt_img.astype(np.float32) - recon_img.astype(np.float32)

        diff_abs = np.abs(gt_img.astype(np.float32) - recon_img.astype(np.float32))
        # 归一化差值图到 [0, 255] 范围以便保存为8位图像
        diff_abs = cv2.normalize(diff_abs, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # 保存差值图（原始浮点数 TIFF）
        diff_path = os.path.join(raw_diff_folder, filename)
        cv2.imwrite(diff_path, diff_img, [cv2.IMWRITE_TIFF_COMPRESSION, 1])

        abs_path = os.path.join(abs_diff_folder, filename)
        cv2.imwrite(abs_path, diff_abs, [cv2.IMWRITE_TIFF_COMPRESSION, 1])

        # 保存伪彩色差值图
        pseudo_path = os.path.join(diff_folder, "pseudo_diffs", filename.replace(".tif", ".png"))
        colorbar_path = os.path.join(diff_folder, "pseudo_diffs", "colorbar.png")
        save_pseudocolor_diff_separately(diff_img, pseudo_path, colorbar_path)

        # 计算各项指标
        psnr_val = calculate_psnr(gt_img, recon_img)
        ssim_val = calculate_ssim(gt_img, recon_img)
        rmse_val = calculate_rmse(gt_img, recon_img)
        nrmse_val = calculate_nrmse(gt_img, recon_img)
        mae_val = calculate_mae(gt_img, recon_img)
        nmae_val = calculate_nmae(gt_img, recon_img)

        # 添加到总指标
        total_metrics["PSNR"].append(psnr_val)
        total_metrics["SSIM"].append(ssim_val)
        total_metrics["RMSE"].append(rmse_val)
        total_metrics["NRMSE"].append(nrmse_val)
        total_metrics["MAE"].append(mae_val)
        total_metrics["NMAE"].append(nmae_val)

        # 添加到分组指标
        group_key = get_group_key(filename)
        group_metrics[group_key]["PSNR"].append(psnr_val)
        group_metrics[group_key]["SSIM"].append(ssim_val)
        group_metrics[group_key]["RMSE"].append(rmse_val)
        group_metrics[group_key]["NRMSE"].append(nrmse_val)
        group_metrics[group_key]["MAE"].append(mae_val)
        group_metrics[group_key]["NMAE"].append(nmae_val)
        group_metrics[group_key]["count"] += 1

        print(f"{filename}:")
        print(f"  PSNR={psnr_val:.2f} dB, SSIM={ssim_val:.4f}")
        print(f"  RMSE={rmse_val:.2f}, NRMSE={nrmse_val:.4f}")
        print(f"  MAE={mae_val:.2f}, NMAE={nmae_val:.4f}\n")

    num_images = len(total_metrics["PSNR"])
    avg_metrics = {
        metric: np.mean(values) if values else 0
        for metric, values in total_metrics.items()
    }

    print("\n=============================================")
    print(f"总体平均指标 (共 {num_images} 张图像):")
    print(f"PSNR: {avg_metrics['PSNR']:.2f} dB")
    print(f"SSIM: {avg_metrics['SSIM']:.4f}")
    print(f"RMSE: {avg_metrics['RMSE']:.2f}")
    print(f"NRMSE: {avg_metrics['NRMSE']:.4f}")
    print(f"MAE: {avg_metrics['MAE']:.2f}")
    print(f"NMAE: {avg_metrics['NMAE']:.4f}")
    print("=============================================")

    print("\n分组指标结果:")
    for group_key in sorted(group_metrics.keys(), key=lambda x: int(x)):
        group = group_metrics[group_key]
        count = group["count"]
        print(f"\n分组 {group_key} (共 {count} 张图像):")
        print(f"  PSNR: {np.mean(group['PSNR']):.2f} dB")
        print(f"  SSIM: {np.mean(group['SSIM']):.4f}")
        print(f"  RMSE: {np.mean(group['RMSE']):.2f}")
        print(f"  NRMSE: {np.mean(group['NRMSE']):.4f}")
        print(f"  MAE: {np.mean(group['MAE']):.2f}")
        print(f"  NMAE: {np.mean(group['NMAE']):.4f}")

    return avg_metrics


if __name__ == "__main__":
    gt_folder = r'D:\A_Python\mimounet_16\DataSet\my_data100_16\valid\sharp'
    recon_folder = r"D:\A_Python\Light-DehazeNet-main\vis_results"
    diff_folder = r"D:\A_Python\mimounet_16\Light-DehazeNet\difference_maps222"

    avg_metrics = evaluate_image_folders(gt_folder, recon_folder, diff_folder)

    print("\n最终平均评估指标：")
    print(f"PSNR: {avg_metrics['PSNR']:.2f} dB")
    print(f"SSIM: {avg_metrics['SSIM']:.4f}")
    print(f"RMSE: {avg_metrics['RMSE']:.2f}")
    print(f"NRMSE: {avg_metrics['NRMSE']:.4f}")
    print(f"MAE: {avg_metrics['MAE']:.2f}")
    print(f"NMAE: {avg_metrics['NMAE']:.4f}")