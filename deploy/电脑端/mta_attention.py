# -*- coding: utf-8 -*-
"""
mta_attention.py
原创注意力机制：MTA 潜道注意力（Mining-Trail Attention）

────────────────────────────────────────────────────────────────
理论背景（原创性说明，用于比赛申报/答辩）
────────────────────────────────────────────────────────────────
潜叶蝇的危害特征是幼虫在番茄叶片内潜食，形成**细长、蜿蜒、局部近似线性
的"潜道/虫道"（mining trail）**。这是其区别于病斑（团块状）、健康叶面
的独特几何先验。

现有检测主流（YOLOv8）的卷积核是各向同性的方形感受野，对"细长条带目标"
的方向延展响应不充分；同时虫道细长、尺度跨度大（从细线到成片虫斑），且
与健康叶面颜色相近、对比度低，导致漏检。而通用注意力（SE 通道、CBAM
通道+空间、坐标注意力 CA）均非针对"细长条带目标"设计，未利用虫道的
几何先验。

MTA 提出三层原创机制，显式建模虫道的"方向延展先验"：

  1. 条带上下文建模（Strip Context）
     用水平/垂直条带池化提取虫道沿横向、纵向的细长延展上下文，区别于
     通用卷积对各向同性位置的等权处理，放大线性结构的响应。

  2. 多尺度虫道感知（Multi-Scale Trail Perception）
     用多个条带尺度（细核捕捉细线虫道、粗核捕捉成片虫斑）融合，适应虫道
     从"细线"到"斑块"的跨尺度变化。

  3. 方向竞争融合（Directional Competition）
     对水平/垂直方向特征做归一化竞争，自适应突出虫道的主导走向，同时抑制
     各向同性的健康叶面背景。

优势：仅用条带池化 + 1×1 卷积，计算开销极低，特别适合树莓派 CPU 部署。

用法：
    from mta_attention import build_mta_model
    model = build_mta_model(model_pt=".../best.pt", attn="MTA", layers=(3,6,9))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# 复用 ultralytics 的 Conv，与 YOLO 结构风格一致
from ultralytics.nn.modules import Conv


def _strip_pool(x, dim, scale):
    """沿指定维度做条带池化，返回细长条带上下文。

    dim=1: 水平条带（每行沿列方向平均） -> (B,C,H,1)
    dim=2: 垂直条带（每列沿行方向平均） -> (B,C,1,W)
    scale: 条带尺寸（决定上下文感受野尺度）
    """
    B, C, H, W = x.shape
    if dim == 1:
        if W <= 1:
            return x
        # 多尺度条带：对输入做 scale 倍下采样后逐行平均
        w = max(1, W // scale)
        xs = F.adaptive_avg_pool2d(x, (H, w))          # (B,C,H,w)
        return F.adaptive_avg_pool2d(xs, (H, 1))       # (B,C,H,1)
    else:
        if H <= 1:
            return x
        h = max(1, H // scale)
        xs = F.adaptive_avg_pool2d(x, (h, W))          # (B,C,h,W)
        return F.adaptive_avg_pool2d(xs, (1, W))       # (B,C,1,W)


class MTA(nn.Module):
    """MTA 潜道注意力（原创）。

    输入 x (B,C,H,W) -> 输出 (B,C,H,W)，形状不变，可无缝嵌入 C2f。
    通过 水平/垂直 多尺度条带池化 + 方向竞争，生成虫道感知权重。
    """

    def __init__(self, c1, ratio=8, scales=(2, 4, 8)):
        super().__init__()
        c_mid = max(c1 // ratio, 8)
        self.scales = scales
        # 方向特征编码：分别压缩水平/垂直条带上下文
        self.conv_h = nn.Sequential(Conv(c1, c_mid, 1, act=False), nn.ReLU(inplace=True))
        self.conv_w = nn.Sequential(Conv(c1, c_mid, 1, act=False), nn.ReLU(inplace=True))
        # 多尺度融合
        self.fuse_h = Conv(c_mid * len(scales), c_mid, 1, act=False)
        self.fuse_w = Conv(c_mid * len(scales), c_mid, 1, act=False)
        # 方向竞争 + 生成通道注意力
        self.fuse = nn.Sequential(
            Conv(2 * c_mid, c1, 1, act=False),
            nn.Sigmoid(),
        )
        self._init_identity()

    def _init_identity(self):
        """恒等初始化：让注意力层初始输出接近恒等映射（输入≈输出）。

        关键：从已训练模型续训时，若注意力层随机初始化会破坏已学特征（性能骤降）。
        令通道注意力 sigmoid 输出接近 1、方向竞争接近 1，则 MTA 初始≈恒等，
        不扰动原网络；训练中注意力层再逐步学习细长虫道的几何先验。
        """
        # 1) 方向编码卷积权重置小，使条带特征接近 0（方向竞争 (1+m)≈1）
        for m in (self.conv_h, self.conv_w):
            if hasattr(m, "conv"):
                nn.init.zeros_(m.conv.weight)
                if m.conv.bias is not None:
                    nn.init.zeros_(m.conv.bias)
        for m in (self.fuse_h, self.fuse_w):
            if isinstance(m, Conv):
                nn.init.zeros_(m.conv.weight)
                if m.conv.bias is not None:
                    nn.init.zeros_(m.conv.bias)
        # 2) 通道注意力输出偏置置大正值，sigmoid≈1（恒等加权）
        c = self.fuse[0].conv
        nn.init.zeros_(c.weight)
        if c.bias is not None:
            nn.init.constant_(c.bias, 6.0)  # sigmoid(6)≈0.9975，衰减<0.25%/层，更接近恒等

    def forward(self, x):
        B, C, H, W = x.shape
        hs, ws = [], []
        for s in self.scales:
            hs.append(_strip_pool(x, 1, s))   # (B,C,H,1)
            ws.append(_strip_pool(x, 2, s))   # (B,C,1,W)
        # 方向特征编码
        hc = self.fuse_h(torch.cat([self.conv_h(h) for h in hs], dim=1))  # (B,c_mid,H,1)
        wc = self.fuse_w(torch.cat([self.conv_w(w) for w in ws], dim=1))  # (B,c_mid,1,W)
        # 广播到全图
        hc = hc.expand(B, hc.shape[1], H, W)
        wc = wc.expand(B, wc.shape[1], H, W)
        # 通道注意力：融合横/纵条带上下文生成各通道权重 (B,C,H,W)
        attn_c = self.fuse(torch.cat([hc, wc], dim=1))
        # 方向竞争空间权重：横/纵方向特征取强并压缩为单通道 (B,1,H,W)，
        # 放大“线性延展强的位置”（虫道所在区域），抑制各向同性背景
        m = torch.max(hc, wc).mean(dim=1, keepdim=True)
        return x * attn_c * (1 + m)


class Bottleneck_MTA(nn.Module):
    """带 MTA 的 Bottleneck（与 ultralytics Bottleneck 签名一致）。"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=1.0, attn="MTA"):
        super().__init__()
        self.cv1 = Conv(c1, c2, k[0], 1)
        self.cv2 = Conv(c2, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.attn = MTA(c2)

    def forward(self, x):
        return x + self.attn(self.cv2(self.cv1(x))) if self.add else self.attn(self.cv2(self.cv1(x)))


class C2f_MTA(nn.Module):
    """集成了 MTA 的 C2f（与 ultralytics C2f 签名一致，可无缝替换原 C2f 层）。"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck_MTA(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0)
            for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


def build_mta_model(model_pt="yolov8n.pt", c2f_ids=(0, 1, 2)):
    """加载模型并把骨干中第 c2f_ids 个 C2f 替换为 C2f_MTA。

    c2f_ids: 相对序号，0 表示骨干中第 1 个 C2f，1 表示第 2 个……
    默认替换前 3 个 C2f（浅层注意力，兼顾性能与部署开销）。
    """
    from ultralytics import YOLO
    from ultralytics.nn.modules import C2f

    yolo = YOLO(model_pt)
    net = yolo.model
    seq = net.model

    new_layers = []
    replaced = 0
    replaced_idx = []
    c2f_counter = 0
    for i, layer in enumerate(seq):
        is_target = isinstance(layer, C2f) and c2f_counter in c2f_ids
        if is_target:
            c1 = layer.cv1.conv.in_channels
            c2 = layer.cv2.conv.out_channels
            n = len(layer.m)
            new_layer = C2f_MTA(c1, c2, n=n, shortcut=False)
            try:
                new_layer.load_state_dict(layer.state_dict(), strict=False)
            except Exception as e:
                print(f"[MTA] 权重继承失败(跳过): {e}")
            # 继承 ultralytics 层连接属性（.f 输入来源、.i 索引、.type、参数量）
            new_layer.i = i
            new_layer.f = layer.f
            new_layer.type = "C2f_MTA"
            new_layer.np = sum(p.numel() for p in new_layer.parameters())
            new_layers.append(new_layer)
            replaced += 1
            replaced_idx.append(i)
        else:
            new_layers.append(layer)
        if isinstance(layer, C2f):
            c2f_counter += 1

    net.model = nn.Sequential(*new_layers)
    net.attention_type = "MTA"
    net.attention_layers = replaced_idx

    # 关键：置空 ckpt，阻止 train() 用 cfg=self.model.yaml 重建模型而覆盖替换层。
    # train() 仅在 self.ckpt 存在时会 get_model(cfg=yaml) 重建；置空后直接用替换后的模型训练。
    yolo.ckpt = None

    # 预热前向，重建通道信息
    from ultralytics.nn.tasks import DetectionModel
    if isinstance(net, DetectionModel):
        with torch.no_grad():
            net.eval()
            try:
                net(torch.zeros(1, 3, 640, 640))
            except Exception as e:
                print(f"[MTA] 预热前向跳过: {e}")

    print(f"[MTA] 已在骨干层 {replaced_idx} 替换为 C2f_MTA，共 {replaced} 处。")
    return yolo


if __name__ == "__main__":
    m = build_mta_model(model_pt="yolov8n.pt", c2f_ids=(0, 1, 2))
    total = sum(p.numel() for p in m.model.parameters())
    print(f"MTA 增强模型参数量: {total / 1e6:.2f} M")
