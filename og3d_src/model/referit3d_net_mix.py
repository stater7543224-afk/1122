import math
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from transformers import BertConfig, BertModel

from .obj_encoder import GTObjEncoder, PcdObjEncoder
from .mmt_module import MMT
from .cmt_module import CMT
from .referit3d_net import get_mlp_head, freeze_bn
from .referit3d_net import ReferIt3DNet


class ReferIt3DNetMix(nn.Module):
    """
    知识蒸馏版本的 ReferIt3DNet。
    使用 GTLabel 模型作为 Teacher，PCD 模型作为 Student，
    通过注意力图（attention）和隐藏状态（hidden state）的 MSE 损失进行蒸馏。
    """

    def __init__(self, config, device):
        super().__init__()
        self.config = config
        self.device = device

        self.teacher_eval_mode = config.get('teacher_eval_mode', False)

        # Teacher 模型：使用 ground-truth 标签作为输入
        teacher_model_cfg = copy.deepcopy(config)
        teacher_model_cfg.model_type = 'gtlabel'
        teacher_model_cfg.obj_encoder.use_color_enc = teacher_model_cfg.obj_encoder.teacher_use_color_enc
        self.teacher_model = ReferIt3DNet(teacher_model_cfg, device)

        # Student 模型：使用点云（PCD）作为输入
        student_model_cfg = copy.deepcopy(config)
        student_model_cfg.model_type = 'gtpcd'
        student_model_cfg.obj_encoder.use_color_enc = student_model_cfg.obj_encoder.student_use_color_enc
        self.student_model = ReferIt3DNet(student_model_cfg, device)

        # 冻结 Teacher 模型参数，不参与梯度更新
        for param in self.teacher_model.parameters():
            param.requires_grad = False

    def prepare_batch(self, batch):
        """将 batch 数据移动到目标设备"""
        outs = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                outs[key] = value.to(self.device)
            else:
                outs[key] = value
        return outs

    def forward(self, batch: dict, compute_loss=False, is_test=False) -> dict:
        """
        前向传播：
        1. Teacher 模型用 GT 标签特征做前向（输出注意力+隐藏状态）
        2. Student 模型用点云特征做前向
        3. 如果需要则计算蒸馏损失
        """
        batch = self.prepare_batch(batch)

        if self.teacher_eval_mode:
            self.teacher_model.eval()

        # Teacher 前向：使用 GT 标签特征
        batch_teacher = {
            'obj_fts': batch['obj_gt_fts'],
            'obj_colors': batch['obj_colors'],
            'obj_locs': batch['obj_locs'],
            'obj_yaw': batch['obj_yaw'],
            'obj_masks': batch['obj_masks'],
            'txt_ids': batch['txt_ids'],
            'txt_masks': batch['txt_masks']
        }
        teacher_outs = self.teacher_model(
            batch_teacher, compute_loss=False,
            output_attentions=True, output_hidden_states=True,
        )
        # 分离 Teacher 输出，阻止梯度回传
        for k, v in teacher_outs.items():
            if isinstance(v, list):
                teacher_outs[k] = [x.detach() for x in v]
            else:
                teacher_outs[k] = v.detach()

        # Student 前向：使用点云特征
        student_outs = self.student_model(
            batch, compute_loss=False,
            output_attentions=True, output_hidden_states=True,
        )

        if compute_loss:
            losses = self.compute_loss(teacher_outs, student_outs, batch)
            return student_outs, losses

        return student_outs

    def compute_loss(self, teacher_outs, student_outs, batch):
        """
        计算蒸馏损失：
        - 从 Student 的基础损失开始（由 student_model.compute_loss 提供）
        - 加上交叉注意力（cross-attention）的 MSE 蒸馏损失
        - 加上自注意力（self-attention）的 MSE 蒸馏损失
        - 加上隐藏状态的 MSE 蒸馏损失
        """
        losses = self.student_model.compute_loss(student_outs, batch)

        # 交叉注意力蒸馏损失：让 Student 的 cross-attention 接近 Teacher
        if self.config.losses.distill_cross_attns > 0:
            cross_attn_masks = batch['obj_masks'].unsqueeze(2) * batch['txt_masks'].unsqueeze(1)
            cross_attn_masks = cross_attn_masks.float()
            cross_attn_sum = cross_attn_masks.sum()
            for i in range(self.config.mm_encoder.num_layers):
                mse_loss = (teacher_outs['all_cross_attns'][i] - student_outs['all_cross_attns'][i]) ** 2
                mse_loss = torch.sum(mse_loss * cross_attn_masks) / cross_attn_sum
                losses['cross_attn_%d' % i] = mse_loss * self.config.losses.distill_cross_attns
                losses['total'] += losses['cross_attn_%d' % i]

        # 自注意力蒸馏损失：让 Student 的 self-attention 接近 Teacher
        if self.config.losses.distill_self_attns > 0:
            self_attn_masks = batch['obj_masks'].unsqueeze(2) * batch['obj_masks'].unsqueeze(1)
            self_attn_masks = self_attn_masks.float()
            self_attn_sum = self_attn_masks.sum()
            for i in range(self.config.mm_encoder.num_layers):
                mse_loss = (teacher_outs['all_self_attns'][i] - student_outs['all_self_attns'][i]) ** 2
                mse_loss = torch.sum(mse_loss * self_attn_masks) / self_attn_sum
                losses['self_attn_%d' % i] = mse_loss * self.config.losses.distill_self_attns
                losses['total'] += losses['self_attn_%d' % i]

        # 隐藏状态蒸馏损失：让 Student 的隐藏状态接近 Teacher
        if self.config.losses.distill_hiddens > 0:
            hidden_masks = batch['obj_masks'].unsqueeze(2).float()
            hidden_sum = hidden_masks.sum() * self.config.hidden_size
            for i in range(self.config.mm_encoder.num_layers + 1):
                mse_loss = (teacher_outs['all_hidden_states'][i] - student_outs['all_hidden_states'][i]) ** 2
                mse_loss = torch.sum(mse_loss * hidden_masks) / hidden_sum
                losses['hidden_state_%d' % i] = mse_loss * self.config.losses.distill_hiddens
                losses['total'] += losses['hidden_state_%d' % i]

        return losses

