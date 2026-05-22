# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
PointNet2 工具函数和自定义算子。
基于 https://github.com/erikwijmans/Pointnet2_PyTorch 修改。

包含：
- 最远点采样 (FPS)
- Ball query 分组
- 三近邻插值
- 分组与收集操作
"""
from __future__ import (
    division,
    absolute_import,
    with_statement,
    print_function,
    unicode_literals,
)
import torch
from torch.autograd import Function
import torch.nn as nn
import pytorch_utils as pt_utils
import sys

try:
    import builtins
except:
    import __builtin__ as builtins

try:
    import pointnet2._ext as _ext
except ImportError:
    if not getattr(builtins, "__POINTNET2_SETUP__", False):
        raise ImportError(
            "Could not import _ext module.\n"
            "Please see the setup instructions in the README: "
            "https://github.com/erikwijmans/Pointnet2_PyTorch/blob/master/README.rst"
        )

if False:
    # Workaround for type hints without depending on the `typing` module
    from typing import *


class RandomDropout(nn.Module):
    """随机 Dropout，以概率 p 丢弃特征"""

    def __init__(self, p=0.5, inplace=False):
        super(RandomDropout, self).__init__()
        self.p = p
        self.inplace = inplace

    def forward(self, X):
        """以均匀分布 [0, p) 的阈值决定是否 dropout"""
        theta = torch.Tensor(1).uniform_(0, self.p)[0]
        return pt_utils.feature_dropout_no_scaling(X, theta, self.train, self.inplace)


class FurthestPointSampling(Function):
    """最远点采样（Furthest Point Sampling）的自定义 CUDA 算子"""

    @staticmethod
    def forward(ctx, xyz, npoint):
        # type: (Any, torch.Tensor, int) -> torch.Tensor
        r"""
        使用迭代最远点采样选择 npoint 个具有最大最小距离的点。

        Args:
            xyz: (B, N, 3) 输入点云，N > npoint
            npoint: 采样点数

        Returns:
            (B, npoint) 采样点的索引
        """
        return _ext.furthest_point_sampling(xyz, npoint)

    @staticmethod
    def backward(xyz, a=None):
        return None, None


furthest_point_sample = FurthestPointSampling.apply


class GatherOperation(Function):
    """根据索引收集特征的自定义 CUDA 算子"""

    @staticmethod
    def forward(ctx, features, idx):
        # type: (Any, torch.Tensor, torch.Tensor) -> torch.Tensor
        r"""
        Args:
            features: (B, C, N) 特征张量
            idx: (B, npoint) 要收集的特征索引

        Returns:
            (B, C, npoint) 收集后的特征
        """
        _, C, N = features.size()

        ctx.for_backwards = (idx, C, N)

        return _ext.gather_points(features, idx)

    @staticmethod
    def backward(ctx, grad_out):
        idx, C, N = ctx.for_backwards

        grad_features = _ext.gather_points_grad(grad_out.contiguous(), idx, N)
        return grad_features, None


gather_operation = GatherOperation.apply


class ThreeNN(Function):
    """查找三个最近邻的自定义 CUDA 算子"""

    @staticmethod
    def forward(ctx, unknown, known):
        # type: (Any, torch.Tensor, torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]
        r"""
        在 known 中找到 unknown 中每个点的三个最近邻。

        Args:
            unknown: (B, n, 3) 待查询点
            known: (B, m, 3) 已知点

        Returns:
            dist: (B, n, 3) 到三个最近邻的 L2 距离
            idx: (B, n, 3) 三个最近邻的索引
        """
        dist2, idx = _ext.three_nn(unknown, known)
        return torch.sqrt(dist2), idx

    @staticmethod
    def backward(ctx, a=None, b=None):
        return None, None


three_nn = ThreeNN.apply


class ThreeInterpolate(Function):
    """三近邻加权线性插值的自定义 CUDA 算子"""

    @staticmethod
    def forward(ctx, features, idx, weight):
        # type(Any, torch.Tensor, torch.Tensor, torch.Tensor) -> Torch.Tensor
        r"""
        对 3 个特征进行加权线性插值。

        Args:
            features: (B, c, m) 被插值的特征
            idx: (B, n, 3) 目标点在 features 中的三个最近邻索引
            weight: (B, n, 3) 插值权重

        Returns:
            (B, c, n) 插值后的特征
        """
        B, c, m = features.size()
        n = idx.size(1)

        ctx.three_interpolate_for_backward = (idx, weight, m)

        return _ext.three_interpolate(features, idx, weight)

    @staticmethod
    def backward(ctx, grad_out):
        # type: (Any, torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        r"""
        Args:
            grad_out: (B, c, n) 输出的梯度

        Returns:
            grad_features: (B, c, m) 特征的梯度
        """
        idx, weight, m = ctx.three_interpolate_for_backward

        grad_features = _ext.three_interpolate_grad(
            grad_out.contiguous(), idx, weight, m
        )

        return grad_features, None, None


three_interpolate = ThreeInterpolate.apply


class GroupingOperation(Function):
    """将特征按照索引分组的自定义 CUDA 算子"""

    @staticmethod
    def forward(ctx, features, idx):
        # type: (Any, torch.Tensor, torch.Tensor) -> torch.Tensor
        r"""
        Args:
            features: (B, C, N) 特征张量
            idx: (B, npoint, nsample) 分组索引

        Returns:
            (B, C, npoint, nsample) 分组后的特征
        """
        B, nfeatures, nsample = idx.size()
        _, C, N = features.size()

        ctx.for_backwards = (idx, N)

        return _ext.group_points(features, idx)

    @staticmethod
    def backward(ctx, grad_out):
        # type: (Any, torch.tensor) -> Tuple[torch.Tensor, torch.Tensor]
        r"""
        Args:
            grad_out: (B, C, npoint, nsample) 输出的梯度

        Returns:
            grad_features: (B, C, N) 特征的梯度
        """
        idx, N = ctx.for_backwards

        grad_features = _ext.group_points_grad(grad_out.contiguous(), idx, N)

        return grad_features, None


grouping_operation = GroupingOperation.apply


class BallQuery(Function):
    """Ball query 自定义 CUDA 算子：在球半径内查找邻域点"""

    @staticmethod
    def forward(ctx, radius, nsample, xyz, new_xyz):
        # type: (Any, float, int, torch.Tensor, torch.Tensor) -> torch.Tensor
        r"""
        Args:
            radius: 球半径
            nsample: 球内最大采样点数
            xyz: (B, N, 3) 所有点坐标
            new_xyz: (B, npoint, 3) 球心坐标

        Returns:
            (B, npoint, nsample) 球内点的索引
        """
        return _ext.ball_query(new_xyz, xyz, radius, nsample)

    @staticmethod
    def backward(ctx, a=None):
        return None, None, None, None


ball_query = BallQuery.apply


class QueryAndGroup(nn.Module):
    r"""
    Ball query 查询 + 特征分组模块。

    以给定点为中心，在半径内查找邻域点并分组特征。

    Args:
        radius: ball query 半径
        nsample: 球内最大采样数
        use_xyz: 是否将 xyz 坐标作为额外特征
        ret_grouped_xyz: 是否返回分组后的 xyz
        normalize_xyz: 是否对局部 xyz 归一化
        sample_uniformly: 是否均匀采样
        ret_unique_cnt: 是否返回唯一点计数
    """

    def __init__(self, radius, nsample, use_xyz=True, ret_grouped_xyz=False, normalize_xyz=False, sample_uniformly=False, ret_unique_cnt=False):
        # type: (QueryAndGroup, float, int, bool) -> None
        super(QueryAndGroup, self).__init__()
        self.radius, self.nsample, self.use_xyz = radius, nsample, use_xyz
        self.ret_grouped_xyz = ret_grouped_xyz
        self.normalize_xyz = normalize_xyz
        self.sample_uniformly = sample_uniformly
        self.ret_unique_cnt = ret_unique_cnt
        if self.ret_unique_cnt:
            assert(self.sample_uniformly)

    def forward(self, xyz, new_xyz, features=None):
        # type: (QueryAndGroup, torch.Tensor. torch.Tensor, torch.Tensor) -> Tuple[Torch.Tensor]
        r"""
        Args:
            xyz: (B, N, 3) 所有点坐标
            new_xyz: (B, npoint, 3) 中心点坐标
            features: (B, C, N) 点云特征

        Returns:
            new_features: (B, 3 + C, npoint, nsample) 分组后的特征
        """
        idx = ball_query(self.radius, self.nsample, xyz, new_xyz)

        if self.sample_uniformly:
            unique_cnt = torch.zeros((idx.shape[0], idx.shape[1]))
            for i_batch in range(idx.shape[0]):
                for i_region in range(idx.shape[1]):
                    unique_ind = torch.unique(idx[i_batch, i_region, :])
                    num_unique = unique_ind.shape[0]
                    unique_cnt[i_batch, i_region] = num_unique
                    sample_ind = torch.randint(0, num_unique, (self.nsample - num_unique,), dtype=torch.long)
                    all_ind = torch.cat((unique_ind, unique_ind[sample_ind]))
                    idx[i_batch, i_region, :] = all_ind


        xyz_trans = xyz.transpose(1, 2).contiguous()
        grouped_xyz = grouping_operation(xyz_trans, idx)  # (B, 3, npoint, nsample)
        grouped_xyz -= new_xyz.transpose(1, 2).unsqueeze(-1)
        if self.normalize_xyz:
            grouped_xyz /= self.radius

        if features is not None:
            grouped_features = grouping_operation(features, idx)
            if self.use_xyz:
                new_features = torch.cat(
                    [grouped_xyz, grouped_features], dim=1
                )  # (B, C + 3, npoint, nsample)
            else:
                new_features = grouped_features
        else:
            assert (
                self.use_xyz
            ), "Cannot have not features and not use xyz as a feature!"
            new_features = grouped_xyz

        ret = [new_features]
        if self.ret_grouped_xyz:
            ret.append(grouped_xyz)
        if self.ret_unique_cnt:
            ret.append(unique_cnt)
        if len(ret) == 1:
            return ret[0]
        else:
            return tuple(ret)


class GroupAll(nn.Module):
    """将所有特征分组成一组的模块（用于全局特征聚合）"""
