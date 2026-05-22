"""
PointNet++ 主干网络：用于点云特征提取。
论文：PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space (https://arxiv.org/abs/1706.02413)
"""
from torch import nn, Tensor
from ..external_tools.pointnet2.pointnet2_modules import PointnetSAModule


def break_up_pc(pc: Tensor) -> [Tensor, Tensor]:
    """
    将点云拆分为 xyz 坐标和特征张量。
    此方法来自 VoteNet 代码库 (https://github.com/facebookresearch/votenet)

    Args:
        pc: 点云 [N, 3 + C]
    Returns:
        xyz 张量和特征张量
    """
    xyz = pc[..., 0:3].contiguous()
    features = (
        pc[..., 3:].transpose(1, 2).contiguous()
        if pc.size(-1) > 3 else None
    )
    return xyz, features


class PointNetPP(nn.Module):
    """
    PointNet++ 编码器。
    通过多层级（Set Abstraction）逐步下采样点云，提取局部到全局的几何特征。

    超参数说明详见原论文。
    """

    def __init__(self, sa_n_points: list,
                 sa_n_samples: list,
                 sa_radii: list,
                 sa_mlps: list,
                 bn=True,
                 use_xyz=True):
        super().__init__()

        n_sa = len(sa_n_points)
        if not (n_sa == len(sa_n_samples) == len(sa_radii) == len(sa_mlps)):
            raise ValueError('超参数长度不匹配')

        # 构建多层 Set Abstraction 模块
        self.encoder = nn.ModuleList()

        for i in range(n_sa):
            self.encoder.append(PointnetSAModule(
                npoint=sa_n_points[i],      # 下采样后的点数
                nsample=sa_n_samples[i],    # 每个中心点的邻域采样数
                radius=sa_radii[i],          # ball query 半径
                mlp=sa_mlps[i],             # 每层的 MLP 维度
                bn=bn,
                use_xyz=use_xyz,
            ))

        # 最后一层全连接，将拼接后的特征映射到最终维度
        out_n_points = sa_n_points[-1] if sa_n_points[-1] is not None else 1
        self.fc = nn.Linear(out_n_points * sa_mlps[-1][-1], sa_mlps[-1][-1])

    def forward(self, features):
        """
        Args:
            features: B x N_objects x N_Points x (3 + C) 或 B x N_Points x (3 + C)
        Returns:
            全局特征向量
        """
        xyz, features = break_up_pc(features)
        for i in range(len(self.encoder)):
            xyz, features = self.encoder[i](xyz, features)

        return self.fc(features.view(features.size(0), -1))
