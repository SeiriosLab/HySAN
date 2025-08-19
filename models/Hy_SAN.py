import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from thop import profile

class ShapeAwareAttention0(nn.Module):
    def __init__(self, in_channels, kernel_size=5, struct_element="disk"):
        """
        基于形态学的 Shape-aware 模块
        :param in_channels: 输入通道数
        :param kernel_size: 形态学核大小（如 5x5）
        :param struct_element: 结构元素类型（"disk", "line", "square"）
        """
        super(ShapeAwareAttention0, self).__init__()
        self.kernel_size = kernel_size
        self.struct_element = struct_element

        # 构建可学习的形态学核（模拟圆形结构）
        if struct_element == "disk":
            self.morph_kernel = self._create_disk_kernel()
        elif struct_element == "line":
            self.morph_kernel = self._create_line_kernel()
        else:
            self.morph_kernel = self._create_square_kernel()

        self.morph_kernel = nn.Parameter(self.morph_kernel, requires_grad=True)

        # 特征融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

        # 注意力分支
        self.attention_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 8, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def _create_disk_kernel(self):
        """创建圆形结构元素"""
        kernel = torch.zeros((1, 1, self.kernel_size, self.kernel_size))
        center = self.kernel_size // 2
        radius = center
        for i in range(self.kernel_size):
            for j in range(self.kernel_size):
                dist = (i - center) ** 2 + (j - center) ** 2
                if dist <= radius ** 2:
                    kernel[0, 0, i, j] = 1.0
        return kernel

    def _create_line_kernel(self):
        """创建直线结构元素"""
        kernel = torch.zeros((1, 1, self.kernel_size, self.kernel_size))
        center = self.kernel_size // 2
        for i in range(self.kernel_size):
            kernel[0, 0, i, center] = 1.0
        return kernel

    def _create_square_kernel(self):
        """创建方形结构元素"""
        return torch.ones((1, 1, self.kernel_size, self.kernel_size))

    def forward(self, x):
        B, C, H, W = x.shape

        # 将原始单通道核扩展成 C 通道的深度可分离卷积核 [C, 1, k, k]
        kernel_expanded = self.morph_kernel.repeat(C, 1, 1, 1)  # [C, 1, 5, 5]

        # 使用 groups=C 实现 depthwise convolution
        morph_feat = F.conv2d(
            x,
            weight=kernel_expanded,
            bias=None,
            stride=1,
            padding=self.kernel_size // 2,
            groups=C
        )

        # 对形态学响应进行平均并生成注意力权重
        morph_attention = torch.sigmoid(morph_feat.mean(dim=1, keepdim=True))  # [B, 1, H, W]

        # Step 2: 特征融合
        combined = torch.cat([x, morph_attention.expand(B, C, H, W)], dim=1)
        fusion_weights = self.fusion(combined)
        weighted_x = x * fusion_weights

        # Step 3: 通道注意力补充
        channel_weights = self.attention_branch(weighted_x)
        out = weighted_x * channel_weights + x  # 残差连接

        return out


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    # Pad to 'same' shape outputs
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    # Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))


class SPPELAN(nn.Module):
    """SPP-ELAN."""

    def __init__(self, c1, c2, c3, k=5):
        """Initializes SPP-ELAN block with convolution and max pooling layers for spatial pyramid pooling."""
        super().__init__()
        self.c = c3
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv3 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv4 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv5 = Conv(4 * c3, c2, 1, 1)

    def forward(self, x):
        """Forward pass through SPPELAN layer."""
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3, self.cv4])
        return self.cv5(torch.cat(y, 1))


class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        super(BasicConv, self).__init__()
        if bias and norm:
            bias = False
        padding = kernel_size // 2
        layers = list()
        if transpose:
            padding = kernel_size // 2 - 1
            layers.append(
                nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        else:
            layers.append(
                nn.Conv2d(in_channel, out_channel, kernel_size, padding=padding, stride=stride, bias=bias))
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class BasicConv_light1(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False,
                 groups=2):
        super(BasicConv_light1, self).__init__()
        # 动态调整分组数
        if in_channel % groups != 0 or out_channel % groups != 0:
            groups = 1  # 如果无法整除，则退化为普通卷积
        # 如果同时启用 bias 和 norm，则禁用 bias
        if bias and norm:
            bias = False
        # 自动计算 padding
        padding = kernel_size // 2 if not transpose else kernel_size // 2 - 1
        # 定义卷积层
        layers = list()
        if transpose:
            # 使用转置卷积（反卷积）
            layers.append(
                nn.ConvTranspose2d(in_channel, out_channel, kernel_size, stride=stride, padding=padding, bias=bias))
        else:
            # 使用 ShuffleNet 的核心思想：分组卷积 + 通道混洗
            if kernel_size > 1:
                # 分组卷积：减少计算复杂度
                layers.append(
                    nn.Conv2d(in_channel, out_channel, kernel_size, stride=stride, padding=padding, groups=groups,
                              bias=bias))
                if norm:
                    layers.append(nn.BatchNorm2d(out_channel))
                if relu:
                    layers.append(nn.ReLU())
                # 通道混洗：增强特征交互能力
                layers.append(ChannelShuffle(groups))
            else:
                # 如果 kernel_size == 1，直接使用普通卷积
                layers.append(
                    nn.Conv2d(in_channel, out_channel, kernel_size, stride=stride, padding=padding, bias=bias))
        # 归一化层
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))  # 默认使用 BatchNorm
        # 激活函数
        if relu:
            layers.append(nn.ReLU())  # 保持与原模块一致
        # 将所有层组合成一个序列
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class ChannelShuffle(nn.Module):
    """实现通道混洗操作"""

    def __init__(self, groups):
        super(ChannelShuffle, self).__init__()
        self.groups = groups

    def forward(self, x):
        batchsize, num_channels, height, width = x.size()
        channels_per_group = num_channels // self.groups
        # 将输入张量的形状调整为 [batchsize, groups, channels_per_group, height, width]
        x = x.view(batchsize, self.groups, channels_per_group, height, width)
        # 转置以重新排列通道
        x = x.transpose(1, 2).contiguous()
        # 展平回原始形状
        x = x.view(batchsize, -1, height, width)
        return x


# 混合策略 ResBlock
class ResBlock(nn.Module):
    def __init__(self, in_channel, out_channel, use_light1=False):
        super(ResBlock, self).__init__()
        if use_light1:
            self.main = nn.Sequential(
                BasicConv_light1(in_channel, out_channel, kernel_size=3, stride=1, relu=True),
                BasicConv_light1(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
            )
        else:
            self.main = nn.Sequential(
                BasicConv(in_channel, out_channel, kernel_size=3, stride=1, relu=True),
                BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
            )

    def forward(self, x):
        return self.main(x) + x


class EBlock(nn.Module):
    def __init__(self, out_channel, num_res=8):
        super(EBlock, self).__init__()
        layers = []
        for i in range(num_res):
            if i < num_res // 2:  # 前半部分使用 light1 的 BasicConv
                layers.append(ResBlock(out_channel, out_channel, use_light1=True))
            else:  # 后半部分使用原始的 BasicConv
                layers.append(ResBlock(out_channel, out_channel, use_light1=False))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class DBlock(nn.Module):
    def __init__(self, channel, num_res=8):
        super(DBlock, self).__init__()
        layers = [ResBlock(channel, channel, use_light1=False) for _ in range(num_res)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class AFF(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(AFF, self).__init__()
        self.conv = nn.Sequential(
            BasicConv(in_channel, out_channel, kernel_size=1, stride=1, relu=True),
            BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        )

    def forward(self, x1, x2, x4):
        x = torch.cat([x1, x2, x4], dim=1)
        return self.conv(x)


class FAM(nn.Module):
    def __init__(self, channel):
        super(FAM, self).__init__()
        self.merge = BasicConv(channel, channel, kernel_size=3, stride=1, relu=False)

    def forward(self, x1, x2):
        x = x1 * x2
        out = x1 + self.merge(x)
        return out


class Hy_SAN(nn.Module):
    def __init__(self, num_res=8):
        super(Hy_SAN, self).__init__()
        base_channel = 32
        self.Encoder = nn.ModuleList([
            EBlock(base_channel, num_res),
            EBlock(base_channel * 2, num_res),
            EBlock(base_channel * 4, num_res),
        ])

        self.ShapeAttns = nn.ModuleList([
            ShapeAwareAttention0(base_channel),
            ShapeAwareAttention0(base_channel * 2),
            ShapeAwareAttention0(base_channel * 4),
        ])

        self.feat_extract = nn.ModuleList([
            BasicConv(1, base_channel, kernel_size=3, relu=True, stride=1),
            BasicConv(base_channel, base_channel * 2, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel * 2, base_channel * 4, kernel_size=3, relu=True, stride=2),
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel * 2, base_channel, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(base_channel, 1, kernel_size=3, relu=False, stride=1)
        ])
        self.Decoder = nn.ModuleList([
            DBlock(base_channel * 4, num_res),
            DBlock(base_channel * 2, num_res),
            DBlock(base_channel, num_res)
        ])
        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),
        ])
        self.ConvsOut = nn.ModuleList(
            [
                BasicConv(base_channel * 4, 1, kernel_size=3, relu=False, stride=1),
                BasicConv(base_channel * 2, 1, kernel_size=3, relu=False, stride=1),
            ]
        )
        self.AFFs = nn.ModuleList([
            AFF(base_channel * 7, base_channel * 1),
            AFF(base_channel * 7, base_channel * 2)
        ])

        self.FAM1 = FAM(base_channel * 4)
        self.SPPELAN1 = SPPELAN(1, base_channel * 4, base_channel * 4, k=5)
        self.FAM2 = FAM(base_channel * 2)
        self.SPPELAN2 = SPPELAN(1, base_channel * 2, base_channel * 2, k=5)

    def forward(self, x):
        x_2 = F.interpolate(x, scale_factor=0.5, recompute_scale_factor=True)
        x_4 = F.interpolate(x_2, scale_factor=0.5, recompute_scale_factor=True)
        z2 = self.SPPELAN2(x_2)
        z4 = self.SPPELAN1(x_4)
        outputs = list()
        x_ = self.feat_extract[0](x)
        res1 = self.Encoder[0](x_)
        res1 = self.ShapeAttns[0](res1)

        z = self.feat_extract[1](res1)
        z = self.FAM2(z, z2)
        res2 = self.Encoder[1](z)
        res2 = self.ShapeAttns[1](res2)

        z = self.feat_extract[2](res2)
        z = self.FAM1(z, z4)
        z = self.Encoder[2](z)
        z = self.ShapeAttns[2](z)

        z12 = F.interpolate(res1, scale_factor=0.5, recompute_scale_factor=True)
        z21 = F.interpolate(res2, scale_factor=2, recompute_scale_factor=True)
        z42 = F.interpolate(z, scale_factor=2, recompute_scale_factor=True)
        z41 = F.interpolate(z42, scale_factor=2, recompute_scale_factor=True)
        res2 = self.AFFs[1](z12, res2, z42)
        res1 = self.AFFs[0](res1, z21, z41)
        z = self.Decoder[0](z)
        z_ = self.ConvsOut[0](z)
        z = self.feat_extract[3](z)
        outputs.append(z_ + x_4)
        z = torch.cat([z, res2], dim=1)
        z = self.Convs[0](z)
        z = self.Decoder[1](z)
        z_ = self.ConvsOut[1](z)
        z = self.feat_extract[4](z)
        outputs.append(z_ + x_2)
        z = torch.cat([z, res1], dim=1)
        z = self.Convs[1](z)
        z = self.Decoder[2](z)
        z = self.feat_extract[5](z)
        outputs.append(z + x)
        return outputs


def build_net(model_name):
    class ModelError(Exception):
        def __init__(self, msg):
            self.msg = msg

        def __str__(self):
            return self.msg

    if model_name == "Hy-SAN":
        return Hy_SAN()
    raise ModelError('Wrong Model! You should chooseHy_SAN.')


if __name__ == "__main__":
    # 创建模型实例
    model_name = "Hy-SAN"
    model = build_net(model_name)
    # 打印模型结构
    print(f"Model: {model_name}")
    print(model)
    # 计算模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters: {total_params}")
    print(f"Trainable Parameters: {trainable_params}")
    # 使用 thop 计算 FLOPs 和参数量
    input_size = (1, 256, 256)  # 输入图像尺寸 (C, H, W)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    dummy_input = torch.randn(1, *input_size).to(device)  # 创建一个 batch=1 的虚拟输入
    flops, params = profile(model, inputs=(dummy_input,))
    print(f"FLOPs: {flops / 1e9:.2f} GFLOPs")
    print(f"Parameters (thop): {params}")