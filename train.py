import os
import torch
from data import train_dataloader
from utils import Adder
from tensorboardX import SummaryWriter
import torch.nn.functional as F
from valid import _valid
from torch.amp import GradScaler, autocast  # 使用新的 AMP API

def MSFRLoss(input_tensor, target_tensor):
    # 计算 FFT
    label_fft = torch.fft.fft2(target_tensor, dim=(-2, -1))
    pred_fft = torch.fft.fft2(input_tensor, dim=(-2, -1))

    # 分别计算实部和虚部的 L1 损失
    loss_real = F.l1_loss(pred_fft.real, label_fft.real)
    loss_imag = F.l1_loss(pred_fft.imag, label_fft.imag)

    # 总损失为实部和虚部损失的加权和
    return loss_real + loss_imag


def _train(model, args):
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # 定义损失函数和优化器
    criterion = torch.nn.L1Loss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, args.lr_steps, args.gamma)

    # 创建模型保存路径
    model_save_path = os.path.join(args.save_path, "model")
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path)

    # 初始化训练参数
    start_epoch = 1  # 默认从第 1 个 epoch 开始
    best_psnr = -1

    # 恢复训练（如果提供了 resume 路径）
    if args.resume:  # 从断点恢复训练
        resume_path = args.resume
        checkpoints = [f for f in os.listdir(resume_path) if f.startswith("model_") and f.endswith(".pth")]
        if checkpoints:
            checkpoints.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))  # 按 epoch 排序
            latest_checkpoint = checkpoints[-1]
            print(f"Resuming training from checkpoint: {latest_checkpoint}")
            state = torch.load(os.path.join(resume_path, latest_checkpoint), weights_only=False)
            start_epoch = int(latest_checkpoint.split("_")[1].split(".")[0]) + 1  # 下一个 epoch
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            model.load_state_dict(state['model'])
            best_psnr = state.get("best_psnr", -1)  # 加载最佳 PSNR 值
            with open(os.path.join(args.log_dir, "training_log.txt"), "a") as log:
                log.write(f"Resumed training from epoch {start_epoch - 1}\n")
        else:
            print("No checkpoint found. Starting training from scratch.")

    # 总 epoch 数
    stopEpoch = args.num_epoch + 1

    # TensorBoard 和日志初始化
    writer = SummaryWriter(args.summary_name)
    epoch_pixel_adder = Adder()
    epoch_fft_adder = Adder()

    # 启用混合精度训练（使用新的 AMP API）
    scaler = GradScaler()

    # 训练循环
    for epoch_idx in range(start_epoch, stopEpoch):
        # 添加显存监控
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            start_mem = torch.cuda.memory_allocated()

        for step, data in enumerate(train_dataloader(args.data_dir, args.batch_size, args.num_worker)):
            image, target = data[0].to(device), data[1].to(device)

            optimizer.zero_grad()

            # 使用新的 autocast API
            with autocast(device_type='cuda'):  # 自动混合精度
                preds = model(image)

                # 多尺度目标
                targetX2 = F.interpolate(target, scale_factor=0.5, mode="bilinear", align_corners=True,
                                         recompute_scale_factor=True)
                targetX4 = F.interpolate(target, scale_factor=0.25, mode="bilinear", align_corners=True,
                                         recompute_scale_factor=True)

                # 内容损失
                l1 = criterion(preds[0], targetX4)
                l2 = criterion(preds[1], targetX2)
                l3 = criterion(preds[2], target)
                loss_content = l1 + l2 + l3

                # 频域损失
                f1 = MSFRLoss(preds[0], targetX4)
                f2 = MSFRLoss(preds[1], targetX2)
                f3 = MSFRLoss(preds[2], target)
                loss_fft = f1 + f2 + f3

                # 总损失
                loss = loss_content + 0.1 * loss_fft

            # 反向传播与优化
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # 累加损失
            epoch_fft_adder(loss_fft.item())
            epoch_pixel_adder(loss_content.item())

            # 主动释放不需要的中间变量
            del preds, targetX2, targetX4, l1, l2, l3, f1, f2, f3, loss_content, loss_fft, loss

            # 每隔一定步数检查显存使用情况，只在必要时清理
            if step % 50 == 0 and torch.cuda.is_available():
                current_mem = torch.cuda.memory_allocated()
                max_mem = torch.cuda.max_memory_allocated()
                if max_mem > 0.9 * torch.cuda.get_device_properties(0).total_memory:  # 如果使用超过90%显存
                    torch.cuda.empty_cache()
                    print(f"显存使用率过高，已清理。当前使用: {current_mem / 1024 ** 3:.2f}GB")

        # 完成一个 epoch，记录参数和损失
        if epoch_idx % args.save_freq == 0:  # 根据 save_freq 决定是否保存
            torch.save({
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "model": model.state_dict(),
                "best_psnr": best_psnr
            }, os.path.join(model_save_path, f"model_{epoch_idx}.pth"))
            with open(os.path.join(args.log_dir, "training_log.txt"), "a") as log:  # 记录保存模型
                log.write(f"Saved model at epoch {epoch_idx}\n")

        # 记录损失到文件
        with open(os.path.join(args.log_dir, "pixel_loss.txt"), "a") as log:
            log.write(f"{epoch_idx}\t{epoch_pixel_adder.average():7.4f}\n")
        with open(os.path.join(args.log_dir, "fft_loss.txt"), "a") as log:
            log.write(f"{epoch_idx}\t{epoch_fft_adder.average():7.4f}\n")

        # 打印当前 epoch 的损失
        print(
            f"Epoch: {epoch_idx}\n pixel Loss: {epoch_pixel_adder.average():7.4f} FFT Loss: {epoch_fft_adder.average():7.4f}")
        with open(os.path.join(args.log_dir, "training_log.txt"), "a") as log:  # 记录每个 epoch 的损失
            log.write(
                f"Epoch {epoch_idx}: Content Loss={epoch_pixel_adder.average():7.4f}, FFT Loss={epoch_fft_adder.average():7.4f}\n")

        # 将损失写入 TensorBoard
        writer.add_scalar("Content Loss", epoch_pixel_adder.average(), global_step=epoch_idx)
        writer.add_scalar("FFT Loss", epoch_fft_adder.average(), global_step=epoch_idx)

        # 重置累加器
        epoch_pixel_adder.reset()
        epoch_fft_adder.reset()
        scheduler.step()

        # 每隔 eval_interval 个 epoch 执行验证和保存图像
        if epoch_idx % args.eval_interval == 0:
            try:
                # 验证前检查显存状态
                if torch.cuda.is_available():
                    current_mem = torch.cuda.memory_allocated()
                    if current_mem > 0.8 * torch.cuda.get_device_properties(0).total_memory:
                        torch.cuda.empty_cache()
                        print("验证前清理显存")

                val_gopro = _valid(model, args, epoch_idx)
                print(f"{epoch_idx} epoch\n Average GOPRO PSNR {val_gopro:.2f} db")
                with open(os.path.join(args.log_dir, "training_log.txt"), "a") as log:  # 记录验证结果
                    log.write(f"Validation at epoch {epoch_idx}: PSNR={val_gopro:.2f}\n")

                writer.add_scalar("PSNR_GOPRO", val_gopro, epoch_idx)
                if val_gopro >= best_psnr:
                    torch.save({"model": model.state_dict()}, os.path.join(model_save_path, "Best.pth"))
                    best_psnr = val_gopro
                    with open(os.path.join(args.log_dir, "training_log.txt"), "a") as log:  # 记录最佳权重保存
                        log.write(f"New best PSNR={best_psnr:.2f} at epoch {epoch_idx}\n")
            except RuntimeError as e:
                print(f"验证失败: {e}")
                torch.cuda.empty_cache()  # 验证失败时清理显存

        # 打印当前epoch的显存使用情况
        if torch.cuda.is_available():
            peak_mem = torch.cuda.max_memory_allocated() - start_mem
            print(f"Epoch {epoch_idx} 峰值显存使用: {peak_mem / 1024 ** 3:.2f}GB")
            with open(os.path.join(args.log_dir, "memory_usage.txt"), "a") as log:
                log.write(f"Epoch {epoch_idx}: 峰值显存使用 {peak_mem / 1024 ** 3:.2f}GB\n")

    # 关闭 TensorBoard
    writer.close()