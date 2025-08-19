import argparse
from torch.backends import cudnn
from models.Hy_SAN import Hy_SAN
from train import _train
import os
'''
params

--lr            学习率，默认值为 1e-4
--weight_decay  权值衰减，默认值为 0
--data_dir      数据集位置，默认值为 "DataSet/my_data10"
--batch_size    批量大小，默认值为 8
--num_worker    数据加载线程数，默认值为 8
--lr_steps      每多少 step 调整一次学习率，默认值为 [(x + 1) * 500 for x in range(3000 // 500)]
--gamma         学习率调整时的衰减因子，默认值为 0.5
--load_param    加载指定 epoch 的参数，默认值为 0（表示不加载）
--save_path     模型保存路径，默认值为 "./output_my_data10"
--resume        恢复训练的路径，默认值为空字符串（""），表示从头训练；如果提供路径，则自动加载该路径下的最新检查点
--num_epoch     总训练轮数，默认值为 3000
--summary_name  TensorBoard 日志路径，默认值为 "runs"
--eval_interval 验证间隔，默认值为 200（每隔 200 个 epoch 进行一次验证）
--save_freq     模型保存频率，默认值为 50（每 50 个 epoch 保存一次模型）
--log_dir       日志文件夹路径，默认值为 "logs_"（日志文件将保存在此文件夹中）
'''

if __name__ == "__main__":
    cudnn.benchmark = True
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    import torch
    import numpy as np
    import random
    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument('--data_dir', type=str, default=r'D:\A_Python\mimounet_16\DataSet\my_data100_16')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_worker', type=int, default=8)
    parser.add_argument('--lr_steps', type=list, default=[(x + 1) * 500 for x in range(3000 // 500)])
    parser.add_argument('--gamma', type=float, default=0.5)
    parser.add_argument('--load_param', type=int, default=0)
    parser.add_argument("--save_path", type=str, default='./output100_ours')
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--num_epoch', type=int, default=3000)
    parser.add_argument("--summary_name", type=str, default="runs")
    parser.add_argument("--eval_interval", type=int, default=1)
    parser.add_argument("--save_freq", type=int, default=1)  # 每 save_freq 个 epoch 保存一次权重
    parser.add_argument("--log_dir", type=str, default="logs100_ours")  # 日志文件夹路径
    parser.add_argument("--resume", type=str, default='', help="Path to the model save folder for resuming (leave empty to start from scratch)")#文件夹目录即可

    args = parser.parse_args()

    # 创建 logs_ 文件夹和日志文件
    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir)

    training_log_file = os.path.join(args.log_dir, "training_log.txt")
    pixel_loss_file = os.path.join(args.log_dir, "pixel_loss.txt")
    fft_loss_file = os.path.join(args.log_dir, "fft_loss.txt")

    # 初始化日志文件
    log_mode = "a" if args.resume else "w"  # 如果 resume，则追加模式；否则写入模式
    with open(training_log_file, log_mode) as log:
        log.write("Training Parameters:\n")
        for arg in vars(args):
            log.write(f"{arg}: {getattr(args, arg)}\n")
        log.write("\nTraining Log:\n")

    with open(pixel_loss_file, log_mode) as log:
        log.write("Epoch\tPixel Loss\n")

    with open(fft_loss_file, log_mode) as log:
        log.write("Epoch\tFFT Loss\n")

    model = Hy_SAN()
    _train(model, args)