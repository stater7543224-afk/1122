import copy

import torch
import torch.nn as nn
import einops

from .backbone.point_net_pp import PointNetPP


class GTObjEncoder(nn.Module):
    """
    基于 Ground-Truth 标签的物体编码器。
    输入可以是类别索引（one-hot/类别向量）或语义特征向量，
    输出固定维度的物体嵌入。
    """

    def __init__(self, config, hidden_size):
        super().__init__()
        self.config = copy.deepcopy(config)
        self.config.hidden_size = hidden_size

        # 如果使用 one-hot 特征，则用 Embedding 层；否则用 Linear 层投影
        if self.config.onehot_ft:
            self.ft_linear = [nn.Embedding(self.config.num_obj_classes, self.config.hidden_size)]
        else:
            self.ft_linear = [nn.Linear(self.config.dim_ft, self.config.hidden_size)]
        self.ft_linear.append(nn.LayerNorm(self.config.hidden_size))
        self.ft_linear = nn.Sequential(*self.ft_linear)

        self.dropout = nn.Dropout(self.config.dropout)

    def forward(self, obj_fts):
        """
        Args:
            obj_fts: LongTensor (batch, num_objs) 或 FloatTensor (batch, num_objs, dim_ft)
        Returns:
            obj_embeds: FloatTensor (batch, num_objs, hidden_size)
        """
        obj_embeds = self.ft_linear(obj_fts)
        obj_embeds = self.dropout(obj_embeds)
        return obj_embeds


class PcdObjEncoder(nn.Module):
    """
    基于点云的物体编码器。
    使用 PointNet++ 对每个物体的点云提取全局特征。
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.pcd_net = PointNetPP(
            sa_n_points=config.sa_n_points,
            sa_n_samples=config.sa_n_samples,
            sa_radii=config.sa_radii,
            sa_mlps=config.sa_mlps,
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, obj_pcds):
        """
        Args:
            obj_pcds: (batch, num_objs, num_points, point_dim) 物体点云
        Returns:
            obj_embeds: (batch, num_objs, hidden_size) 物体嵌入
        """
        batch_size, num_objs, _, _ = obj_pcds.size()

        # 逐 batch 处理以节省 GPU 显存
        # 注：PointNet++ 的实现方式导致逐 batch 处理比 reshape 更省显存
        obj_embeds = []
        for i in range(batch_size):
            obj_embeds.append(self.pcd_net(obj_pcds[i]))
        obj_embeds = torch.stack(obj_embeds, 0)

        obj_embeds = self.dropout(obj_embeds)
        return obj_embeds


class ObjColorEncoder(nn.Module):
    """
    物体颜色编码器。
    输入为 GMM（高斯混合模型）拟合的颜色分布（权重+均值），
    通过加权求和得到颜色嵌入。
    """

    def __init__(self, hidden_size, dropout=0):
        super().__init__()
        self.ft_linear = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.ReLU(),
            nn.LayerNorm(hidden_size, eps=1e-12),
            nn.Dropout(dropout)
        )

    def forward(self, obj_colors):
        """
        Args:
            obj_colors: (batch, n_objs, n_clusters, 4) 每个聚类有 weight + RGB mean
        Returns:
            embeds: (batch, n_objs, hidden_size) 加权后的颜色嵌入
        """
        gmm_weights = obj_colors[..., :1]  # (b, n, k, 1)
        gmm_means = obj_colors[..., 1:]  # (b, n, k, 3)

        # 将每个聚类的均值映射到隐藏空间后按权重求和
        embeds = torch.sum(self.ft_linear(gmm_means) * gmm_weights, dim=2)
        return embeds
        