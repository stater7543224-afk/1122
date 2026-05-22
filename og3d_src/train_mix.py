"""
=============================================================================
 Student 模型蒸馏训练 —— Teacher-Student 知识蒸馏
=============================================================================
 对应论文：Language Conditioned Spatial Relation Reasoning for 3D Object
           Grounding (NeurIPS 2022) Section 4.2。
 论文链接：https://arxiv.org/abs/2211.09646

 目标：在 Teacher 模型（基于真实语义标签）的指导下，训练 Student 模型
       （基于 3D 点云）。Student 通过模仿 Teacher 的注意力图和隐藏状态，
       学习从原始点云中推理空间关系和定位目标物体，无需依赖真实语义标签。

 核心设定（对应 nr3d_gtlabelpcd_mix_model.yaml）：
   - Teacher 模型（冻结）：使用 GT 语义标签 → 提供注意力/隐藏状态蒸馏目标
   - Student 模型（训练）：使用点云（PointNet++ 编码）→ 模仿 Teacher
   - 多模态融合：CMT（Cross-Modal Transformer），Teacher 和 Student
     共享相同的空间自注意力结构
   - 蒸馏目标：cross-attention MSE + self-attention MSE + hidden state MSE
   - 基础损失：Student 自身的目标定位交叉熵 + 辅助分类损失
   - 训练 100 个 epoch（点云任务需要更多迭代）

 知识蒸馏流程（每步训练）：
   1. Teacher 以 GT 类别特征（GloVe）为输入做前向
      → 输出 decoder 各层的 cross-attn、self-attn 和 hidden states
   2. Student 以物体点云（PointNet++ 特征）为输入做前向
      → 输出与 Teacher 结构对齐的 cross-attn、self-attn 和 hidden states
   3. 蒸馏损失：
        L_total = L_task + λ1 * ΣMSE(A_cross) + λ2 * ΣMSE(A_self) + λ3 * ΣMSE(H)
      - L_task: Student 的标准定位损失（使用真实 target 计算 loss，但
        物体输入只有点云，没有语义标签）
      - MSE(A_cross): 各层 cross-attention 的逐像素 MSE
      - MSE(A_self): 各层 self-attention 的逐像素 MSE
      - MSE(H): 各层 hidden states 的逐元素 MSE
   4. 反向传播更新 Student（Teacher 冻结）

 与论文实验的对应关系：
   - Table 1 Teacher: train.py（GT label 监督训练）
   - Table 1 Student (Ours): train_mix.py（本文件，蒸馏训练）
   - 消融实验：调整 distill_cross_attns / distill_self_attns / distill_hiddens
     可分别测试各蒸馏分支的贡献（论文 Table 4）
=============================================================================
"""
import os
import sys
import json
import numpy as np
import time
from collections import defaultdict
from tqdm import tqdm
from easydict import EasyDict
import pprint

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from utils.logger import LOGGER, TB_LOGGER, AverageMeter, RunningMeter, add_log_to_file
from utils.save import ModelSaver, save_training_meta
from utils.misc import NoOp, set_random_seed, set_cuda, wrap_model
from utils.distributed import all_gather

from optim import get_lr_sched_decay_rate
from optim.misc import build_optimizer

from parser import load_parser, parse_with_config

from data.gtlabelpcd_dataset import GTLabelPcdDataset, gtlabelpcd_collate_fn

from model.referit3d_net_mix import ReferIt3DNetMix


def build_datasets(data_cfg):
    """
    构建蒸馏训练用的混合数据集。
    ---------------------------------------------------------------
    GTLabelPcdDataset 同时提供两种模态的特征：
      - obj_gt_fts: 语义类别向量（GloVe）→ Teacher 的输入
      - obj_fts: 点云数据（xyz+rgb）→ Student 的输入

    每个样本在索引时同时加载这两种特征，保证 Teacher 和 Student
    在同一个 batch 中看到对齐的场景数据。
    """
    trn_dataset = GTLabelPcdDataset(
        data_cfg.trn_scan_split, data_cfg.anno_file,
        data_cfg.scan_dir, data_cfg.category_file,
        cat2vec_file=data_cfg.cat2vec_file,
        random_rotate=data_cfg.get('random_rotate', False),
        max_txt_len=data_cfg.max_txt_len, max_obj_len=data_cfg.max_obj_len,
        keep_background=data_cfg.get('keep_background', False),
        num_points=data_cfg.num_points, in_memory=True,
        gt_scan_dir=data_cfg.get('gt_scan_dir', None),
        iou_replace_gt=data_cfg.get('iou_replace_gt', 0),
    )
    val_dataset = GTLabelPcdDataset(
        data_cfg.val_scan_split, data_cfg.anno_file,
        data_cfg.scan_dir, data_cfg.category_file,
        cat2vec_file=data_cfg.cat2vec_file,
        max_txt_len=None, max_obj_len=None, random_rotate=False,
        keep_background=data_cfg.get('keep_background', False),
        num_points=data_cfg.num_points, in_memory=True,
        gt_scan_dir=data_cfg.get('gt_scan_dir', None),
        iou_replace_gt=data_cfg.get('iou_replace_gt', 0),
    )
    return trn_dataset, val_dataset


def main(opts):
    """
    ===========================================================================
     Teacher-Student 知识蒸馏训练主流程
    ===========================================================================
    执行步骤：
      1. 初始化分布式环境
      2. 创建 ReferIt3DNetMix（含 Teacher 和 Student 两个子网络）
      3. 分别加载 Teacher（train.py 产出的 checkpoint）和 Student 权重
      4. 加载 GTLabelPcdDataset
      5. 构建优化器（只更新 Student 参数）
      6. 蒸馏训练 100 个 epoch
      7. 每轮验证 Student 性能，保存最佳 checkpoint

    数据集分工：
      - Teacher 接收 obj_gt_fts（GloVe 语义向量）
      - Student 接收 obj_fts（PointNet++ 点云特征）
      - 文本输入 txt_ids / txt_masks 两者共享
      - 真实目标索引 tgt_obj_idxs 用于 Student 的基础定位损失
    ===========================================================================
    """
    # -------------------- 1. 分布式初始化 --------------------
    default_gpu, n_gpu, device = set_cuda(opts)

    if default_gpu:
        LOGGER.info(
            'device: {} n_gpu: {}, distributed training: {}'.format(
                device, n_gpu, bool(opts.local_rank != -1)
            )
        )

    seed = opts.seed
    if opts.local_rank != -1:
        seed += opts.rank
    set_random_seed(seed)

    if default_gpu:
        if not opts.test:
            save_training_meta(opts)
            TB_LOGGER.create(os.path.join(opts.output_dir, 'logs'))
            model_saver = ModelSaver(os.path.join(opts.output_dir, 'ckpts'))
            add_log_to_file(os.path.join(opts.output_dir, 'logs', 'log.txt'))
    else:
        LOGGER.disabled = True
        pbar = NoOp()
        model_saver = NoOp()

    # -------------------- 2. 构建 Teacher + Student 双模型 --------------------
    # ReferIt3DNetMix 包含两个独立但结构对称的子网络：
    #   teacher_model: ReferIt3DNet(model_type='gtlabel') —— 冻结
    #   student_model: ReferIt3DNet(model_type='gtpcd')   —— 训练
    # 两者共享相同的 CMT 解码器结构（含 Spatial Self-Attention），
    # 区别仅在物体编码器（GloVe 向量 vs PointNet++ 点云特征）
    model_config = EasyDict(opts.model)
    model = ReferIt3DNetMix(model_config, device)

    num_weights, num_trainable_weights = 0, 0
    for p in model.parameters():
        psize = np.prod(p.size())
        num_weights += psize
        if p.requires_grad:
            num_trainable_weights += psize
    LOGGER.info('#weights: %d, #trainable weights: %d', num_weights, num_trainable_weights)

    # -------------------- 3. 加载权重 --------------------
    # 加载 Teacher 预训练权重（来自 train.py 产出的 checkpoint）
    # Student 可选从预训练 PointNet++ 编码器初始化
    # 以 README 命令为例：
    #   --resume_files ../exprs/pcd_clf_pre/ckpts/model_epoch_100.pt \
    #                  ../exprs/gtlabels/nr3d/ckpts/model_epoch_49.pt
    #   第一个文件 → Student 的 PointNet++ backbone 初始化
    #   第二个文件 → Teacher 的全部权重加载
    if opts.resume_files:
        checkpoint = {}
        for resume_file in opts.resume_files:
            new_checkpoints = torch.load(resume_file, map_location=lambda storage, loc: storage)
            for k, v in new_checkpoints.items():
                if k not in checkpoint:
                    checkpoint[k] = v
        if len(opts.resume_files) == 1:
            model.load_state_dict(checkpoint)

        # 分别加载 Teacher 和 Student
        model.teacher_model.load_state_dict(checkpoint, strict=False)
        if opts.resume_student:
            model.student_model.load_state_dict(checkpoint, strict=False)
        else:
            student_checkpoint = torch.load(
                opts.resume_files[0], map_location=lambda storage, loc: storage
            )
            model.student_model.load_state_dict(student_checkpoint, strict=False)

    model_cfg = model.config
    model = wrap_model(model, device, opts.local_rank)

    # -------------------- 4. 加载数据集 --------------------
    data_cfg = EasyDict(opts.dataset)
    trn_dataset, val_dataset = build_datasets(data_cfg)
    collate_fn = gtlabelpcd_collate_fn
    LOGGER.info('train #scans %d, #data %d' % (len(trn_dataset.scan_ids), len(trn_dataset)))
    LOGGER.info('val #scans %d, #data %d' % (len(val_dataset.scan_ids), len(val_dataset)))

    # DataLoader
    if opts.local_rank == -1:
        trn_sampler = None
        pre_epoch = lambda e: None
    else:
        size = dist.get_world_size()
        trn_sampler = DistributedSampler(
            trn_dataset, num_replicas=size, rank=dist.get_rank(), shuffle=True
        )
        pre_epoch = trn_sampler.set_epoch

    trn_dataloader = DataLoader(
        trn_dataset, batch_size=opts.batch_size,
        shuffle=True if trn_sampler is None else False,
        num_workers=opts.num_workers, collate_fn=collate_fn,
        pin_memory=True, drop_last=False, prefetch_factor=1,
        sampler=trn_sampler
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=opts.batch_size, shuffle=False,
        num_workers=opts.num_workers, collate_fn=collate_fn,
        pin_memory=True, drop_last=False, prefetch_factor=1,
    )
    opts.num_train_steps = len(trn_dataloader) * opts.num_epoch

    # 测试模式
    if opts.test:
        val_log, out_preds = validate(model, model_cfg, val_dataloader, return_preds=True)
        pred_dir = os.path.join(opts.output_dir, 'preds')
        os.makedirs(pred_dir, exist_ok=True)
        json.dump(out_preds, open(os.path.join(pred_dir, 'val_outs.json'), 'w'))
        return

    # -------------------- 5. 优化器 --------------------
    # 只优化 Student 的网络参数（Teacher 已在 ReferIt3DNetMix 中冻结）
    optimizer, init_lrs = build_optimizer(model, opts)

    LOGGER.info(f"***** Running training with {opts.world_size} GPUs *****")
    LOGGER.info("  Batch size = %d",
                opts.batch_size if opts.local_rank == -1 else opts.batch_size * opts.world_size)
    LOGGER.info("  Num epoch = %d, num steps = %d", opts.num_epoch, opts.num_train_steps)

    # -------------------- 6. 蒸馏训练循环 --------------------
    # 每个 batch 的蒸馏过程（在 ReferIt3DNetMix.forward 内完成）：
    #
    #   1. Teacher 前向（GT 语义特征 → 注意力图 / 隐藏状态）
    #      Teacher 的所有输出经 .detach() 切断梯度
    #
    #   2. Student 前向（点云特征 → 注意力图 / 隐藏状态）
    #      Student 输出参与梯度计算
    #
    #   3. 计算损失（在 ReferIt3DNetMix.compute_loss 内）：
      #     基础损失 + 蒸馏损失
    #      a) Student 基础损失（计算定位交叉熵 + 辅助分类损失）
    #      b) cross-attn 蒸馏: 各层 Teacher/Student cross-attention 的 MSE
    #      c) self-attn 蒸馏: 各层 Teacher/Student self-attention 的 MSE
    #      d) hidden state 蒸馏: 各层 Teacher/Student 隐藏状态的 MSE
    #
    #   4. 反向传播仅更新 Student 参数

    avg_metrics = defaultdict(AverageMeter)
    global_step = 0

    model.train()
    optimizer.zero_grad()
    optimizer.step()

    if default_gpu:
        val_log = validate(model, model_cfg, val_dataloader)

    val_best_scores = {'epoch': -1, 'acc/og3d': -float('inf')}
    epoch_iter = range(opts.num_epoch)
    if default_gpu:
        epoch_iter = tqdm(epoch_iter)
    for epoch in epoch_iter:
        pre_epoch(epoch)

        start_time = time.time()
        batch_iter = trn_dataloader
        if default_gpu:
            batch_iter = tqdm(batch_iter)
        for batch in batch_iter:
            batch_size = len(batch['scan_ids'])

            # 蒸馏前向（Teacher → Student 知识迁移的核心步骤）
            result, losses = model(batch, compute_loss=True)
            losses['total'].backward()

            global_step += 1
            lr_decay_rate = get_lr_sched_decay_rate(global_step, opts)
            for kp, param_group in enumerate(optimizer.param_groups):
                param_group['lr'] = lr_this_step = init_lrs[kp] * lr_decay_rate
            TB_LOGGER.add_scalar('lr', lr_this_step, global_step)

            # 记录所有损失（含各层蒸馏损失）
            loss_dict = {'loss/%s' % lk: lv.data.item() for lk, lv in losses.items()}
            for lk, lv in loss_dict.items():
                avg_metrics[lk].update(lv, n=batch_size)
            TB_LOGGER.log_scalar_dict(loss_dict)
            TB_LOGGER.step()

            if opts.grad_norm != -1:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), opts.grad_norm
                )
                TB_LOGGER.add_scalar('grad_norm', grad_norm, global_step)
            optimizer.step()
            optimizer.zero_grad()

        LOGGER.info(
            'Epoch %d, lr: %.6f, %s', epoch + 1,
            optimizer.param_groups[-1]['lr'],
            ', '.join(['%s: %.4f' % (lk, lv.avg) for lk, lv in avg_metrics.items()])
        )

        # 验证 Student 性能
        if default_gpu and (epoch + 1) % opts.val_every_epoch == 0:
            LOGGER.info(f'------Epoch {epoch + 1}: start validation (val)------')
            val_log = validate(model, model_cfg, val_dataloader)
            TB_LOGGER.log_scalar_dict(
                {f'valid/{k}': v.avg for k, v in val_log.items()}
            )
            output_model_file = model_saver.save(
                model, epoch + 1, optimizer=optimizer, save_latest_optim=True
            )
            if val_log['acc/og3d'].avg > val_best_scores['acc/og3d']:
                val_best_scores['acc/og3d'] = val_log['acc/og3d'].avg
                val_best_scores['epoch'] = epoch + 1
                model_saver.remove_previous_models(epoch + 1)
            else:
                os.remove(output_model_file)

    LOGGER.info('Finished training!')
    LOGGER.info(
        'best epoch: %d, best acc/og3d %.4f', val_best_scores['epoch'], val_best_scores['acc/og3d']
    )


@torch.no_grad()
def validate(model, model_cfg, val_dataloader, niters=None, return_preds=False):
    """
    蒸馏模型验证函数。
    评估 Student（点云输入）在验证集上的各项指标。
    """
    model.eval()

    avg_metrics = defaultdict(AverageMeter)
    out_preds = {}
    for ib, batch in enumerate(val_dataloader):
        batch_size = len(batch['scan_ids'])
        # result 来自 Student（详见 ReferIt3DNetMix.forward）
        result, losses = model(batch, compute_loss=True, is_test=True)

        loss_dict = {'loss/%s' % lk: lv.data.item() for lk, lv in losses.items()}
        for lk, lv in loss_dict.items():
            avg_metrics[lk].update(lv, n=batch_size)

        og3d_preds = torch.argmax(result['og3d_logits'], dim=1).cpu()
        avg_metrics['acc/og3d'].update(
            torch.mean((og3d_preds == batch['tgt_obj_idxs']).float()).item(),
            n=batch_size
        )
        avg_metrics['acc/og3d_class'].update(
            torch.mean(
                (batch['obj_classes'].gather(1, og3d_preds.unsqueeze(1)).squeeze(1)
                 == batch['tgt_obj_classes']).float()
            ).item(),
            n=batch_size
        )
        if model_cfg.losses.obj3d_clf:
            obj3d_clf_preds = torch.argmax(result['obj3d_clf_logits'], dim=2).cpu()
            avg_metrics['acc/obj3d_clf'].update(
                (obj3d_clf_preds[batch['obj_masks']] == batch['obj_classes'][batch['obj_masks']]).float().mean().item(),
                n=batch['obj_masks'].sum().item()
            )
        if model_cfg.losses.obj3d_clf_pre:
            obj3d_clf_preds = torch.argmax(result['obj3d_clf_pre_logits'], dim=2).cpu()
            avg_metrics['acc/obj3d_clf_pre'].update(
                (obj3d_clf_preds[batch['obj_masks']] == batch['obj_classes'][batch['obj_masks']]).float().mean().item(),
                n=batch['obj_masks'].sum().item()
            )
        if model_cfg.losses.txt_clf:
            txt_clf_preds = torch.argmax(result['txt_clf_logits'], dim=1).cpu()
            avg_metrics['acc/txt_clf'].update(
                (txt_clf_preds == batch['tgt_obj_classes']).float().mean().item(),
                n=batch_size
            )
        if model_cfg.losses.get('rot_clf', False):
            for il in model_cfg.mm_encoder.rot_layers:
                rot_clf_preds = result['all_rot_preds'][il].cpu()
                gt_views = batch['target_views']
                gt_view_mask = gt_views != -100
                avg_metrics['acc/rot_clf_%d' % il].update(
                    (rot_clf_preds == gt_views)[gt_view_mask].float().mean().item(),
                    n=torch.sum(gt_view_mask)
                )
        if model_cfg.losses.get('txt_contrast', False):
            txt_ctr_preds = result['txt_pos_sims'] > torch.max(result['txt_neg_sims'], 1)[0]
            txt_ctr_preds = txt_ctr_preds.cpu().float()
            avg_metrics['acc/txt_contrast'].update(
                txt_ctr_preds.mean().item(),
                n=batch_size
            )

        if return_preds:
            for ib in range(batch_size):
                out_preds[batch['item_ids'][ib]] = {
                    'obj_ids': batch['obj_ids'][ib],
                    'obj_logits': result['og3d_logits'][ib, :batch['obj_lens'][ib]].data.cpu().numpy().tolist(),
                }
        if niters is not None and ib >= niters:
            break
    LOGGER.info(', '.join(['%s: %.4f' % (lk, lv.avg) for lk, lv in avg_metrics.items()]))

    model.train()
    if return_preds:
        return avg_metrics, out_preds
    return avg_metrics


def build_args():
    parser = load_parser()
    opts = parse_with_config(parser)

    if os.path.exists(opts.output_dir) and os.listdir(opts.output_dir):
        LOGGER.warning(
            "Output directory ({}) already exists and is not empty.".format(
                opts.output_dir
            )
        )
    return opts


if __name__ == '__main__':
    args = build_args()
    pprint.pprint(args)
    main(args)
