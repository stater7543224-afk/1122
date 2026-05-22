"""
=============================================================================
 Teacher 模型训练 —— 基于真实语义标签的 3D 目标定位
=============================================================================
 对应论文：Language Conditioned Spatial Relation Reasoning for 3D Object
           Grounding (NeurIPS 2022) Section 4.1。
 论文链接：https://arxiv.org/abs/2211.09646

 目标：使用数据集提供的真实物体语义标签（ground-truth object labels）训练
       Teacher 模型。该模型作为后续 Teacher-Student 知识蒸馏流程中的"教师"，
       为 Student 提供注意力图（attention maps）和隐藏状态（hidden states）
       的蒸馏目标。

 核心设定（论文 Teacher Baseline）：
   - 物体编码器：使用语义类别向量（GloVe 词向量）作为物体特征
   - 文本编码器：BERT
   - 多模态融合：CMT (Cross-Modal Transformer)，核心是论文提出的
     Language-Conditioned Spatial Self-Attention 层，
     在自注意力中融入物体间空间关系（距离/朝向），受语言特征调制
   - 损失函数：目标定位交叉熵 + 物体分类辅助损失 + 文本分类辅助损失
   - 评估指标：og3d 定位准确率（Acc@1）
   - 固定超参数（nr3d_gtlabel_model.yaml）：
       lr=5e-4, batch_size=128, AdamW, cosine decay, warmup=5000 steps,
       num_epoch=50, grad_norm=5.0

 与后续知识蒸馏的关系：
   训练好的 Teacher 权重将加载到蒸馏框架中冻结，为 Student 提供
   cross-attention、self-attention 和 hidden states 的模仿目标，
   实现从语义标签空间到点云特征空间的知识迁移。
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

from data.gtlabel_dataset import GTLabelDataset, gtlabel_collate_fn
from data.gtpcd_dataset import GTPcdDataset, gtpcd_collate_fn

from model.referit3d_net import ReferIt3DNet


def build_gtlabel_datasets(data_cfg):
    """
    构建 Teacher 模型数据集。
    ---------------------------------------------------------------
    Teacher 使用 GTLabelDataset：物体特征来自语义类别向量（GloVe），
    而非点云。类别信息来自 ScanNet 标注的真实语义标签。

    训练集：启用随机旋转数据增强（0/90/180/270 度）。
    验证集：不做数据增强、不裁剪序列长度，用于完整评估。
    """
    trn_dataset = GTLabelDataset(
        data_cfg.trn_scan_split, data_cfg.anno_file,
        data_cfg.scan_dir, data_cfg.category_file,
        cat2vec_file=data_cfg.cat2vec_file,
        max_txt_len=data_cfg.max_txt_len, max_obj_len=data_cfg.max_obj_len,
        keep_background=data_cfg.keep_background,
        random_rotate=data_cfg.random_rotate,
        gt_scan_dir=data_cfg.get('gt_scan_dir', None),
        iou_replace_gt=data_cfg.get('iou_replace_gt', 0),
    )
    val_dataset = GTLabelDataset(
        data_cfg.val_scan_split, data_cfg.anno_file,
        data_cfg.scan_dir, data_cfg.category_file,
        cat2vec_file=data_cfg.cat2vec_file,
        max_txt_len=None, max_obj_len=None,
        keep_background=data_cfg.keep_background,
        random_rotate=False,
        gt_scan_dir=data_cfg.get('gt_scan_dir', None),
        iou_replace_gt=data_cfg.get('iou_replace_gt', 0),
    )
    return trn_dataset, val_dataset


def build_gtpcd_datasets(data_cfg):
    """构建点云数据集（仅 model_type='gtpcd' 时使用）"""
    trn_dataset = GTPcdDataset(
        data_cfg.trn_scan_split, data_cfg.anno_file,
        data_cfg.scan_dir, data_cfg.category_file,
        cat2vec_file=data_cfg.cat2vec_file,
        random_rotate=data_cfg.random_rotate,
        max_txt_len=data_cfg.max_txt_len, max_obj_len=data_cfg.max_obj_len,
        keep_background=data_cfg.keep_background,
        num_points=data_cfg.num_points, in_memory=True,
    )
    val_dataset = GTPcdDataset(
        data_cfg.val_scan_split, data_cfg.anno_file,
        data_cfg.scan_dir, data_cfg.category_file,
        cat2vec_file=data_cfg.cat2vec_file,
        max_txt_len=None, max_obj_len=None, random_rotate=False,
        keep_background=data_cfg.keep_background,
        num_points=data_cfg.num_points, in_memory=True,
    )
    return trn_dataset, val_dataset


def main(opts):
    """
    ===========================================================================
     Teacher 模型主训练流程
    ===========================================================================
    执行步骤：
      1. 初始化分布式训练环境
      2. 创建 ReferIt3DNet (model_type='gtlabel') —— Teacher 模型
      3. 加载 GTLabel 训练/验证数据集
      4. 构建 AdamW 优化器（cosine lr decay + warmup）
      5. 训练 50 个 epoch
      6. 每轮在验证集上评估并保存最佳 checkpoint

    损失构成：
      - og3d_loss: 目标定位交叉熵（主损失）
      - obj3d_clf_loss: 物体分类辅助损失（帮助模型理解物体语义）
      - obj3d_clf_pre_loss: 编码前物体分类（约束编码器输出）
      - txt_clf_loss: 文本分类辅助损失（帮助模型理解类别描述）
        详见 ReferIt3DNet.compute_loss()
    ===========================================================================
    """
    # -------------------- 1. 分布式训练初始化 --------------------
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

    # -------------------- 2. 构建 Teacher 模型 --------------------
    # Teacher 使用 gtlabel 模式：物体编码器输入语义类别 GloVe 向量
    model_config = EasyDict(opts.model)
    model = ReferIt3DNet(model_config, device)

    num_weights, num_trainable_weights = 0, 0
    for p in model.parameters():
        psize = np.prod(p.size())
        num_weights += psize
        if p.requires_grad:
            num_trainable_weights += psize
    LOGGER.info('#weights: %d, #trainable weights: %d', num_weights, num_trainable_weights)

    # 可选的断点恢复
    if opts.resume_files:
        checkpoint = {}
        for resume_file in opts.resume_files:
            new_checkpoints = torch.load(resume_file, map_location=lambda storage, loc: storage)
            for k, v in new_checkpoints.items():
                if k not in checkpoint:
                    checkpoint[k] = v
        print('resume #params:', len(checkpoint),
              len([n for n in checkpoint.keys() if n in model.state_dict()]))
        for n in checkpoint.keys():
            if n not in model.state_dict():
                print(n, checkpoint[n].size())
        model.load_state_dict(checkpoint, strict=False)

    model_cfg = model.config
    model = wrap_model(model, device, opts.local_rank)

    # -------------------- 3. 加载数据集 --------------------
    data_cfg = EasyDict(opts.dataset)
    if model_config.model_type == 'gtlabel':
        trn_dataset, val_dataset = build_gtlabel_datasets(data_cfg)
        collate_fn = gtlabel_collate_fn
    elif model_config.model_type == 'gtpcd':
        trn_dataset, val_dataset = build_gtpcd_datasets(data_cfg)
        collate_fn = gtpcd_collate_fn
    LOGGER.info('train #scans %d, #data %d' % (len(trn_dataset.scan_ids), len(trn_dataset)))
    LOGGER.info('val #scans %d, #data %d' % (len(val_dataset.scan_ids), len(val_dataset)))

    # -------------------- 4. DataLoader --------------------
    if opts.local_rank == -1:
        trn_sampler = None
        pre_epoch = lambda e: None
        real_batch_size = opts.batch_size
    else:
        size = dist.get_world_size()
        trn_sampler = DistributedSampler(
            trn_dataset, num_replicas=size, rank=dist.get_rank(), shuffle=True
        )
        pre_epoch = trn_sampler.set_epoch
        real_batch_size = opts.batch_size * size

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

    # 纯测试模式
    if opts.test:
        val_log, out_preds = validate(model, model_cfg, val_dataloader, return_preds=True)
        pred_dir = os.path.join(opts.output_dir, 'preds')
        os.makedirs(pred_dir, exist_ok=True)
        json.dump(out_preds, open(os.path.join(pred_dir, 'val_outs.json'), 'w'))
        return

    # -------------------- 5. 优化器 --------------------
    # AdamW: lr=5e-4, betas=(0.9, 0.98), weight_decay=0.01
    # BERT 编码器学习率倍率设为 0.1（微调而非从头训练）
    optimizer, init_lrs = build_optimizer(model, opts)
    if opts.resume_optimizer is not None:
        optimizer_state = torch.load(opts.resume_optimizer)
        print('load optimizer epoch: %d, weights: %d' % (
            optimizer_state['epoch'], len(optimizer_state['optimizer']))
        )
        optimizer.load_state_dict(optimizer_state['optimizer'])

    LOGGER.info(f"***** Running training with {opts.world_size} GPUs *****")
    LOGGER.info("  Batch size = %d",
                opts.batch_size if opts.local_rank == -1 else opts.batch_size * opts.world_size)
    LOGGER.info("  Num epoch = %d, num steps = %d", opts.num_epoch, opts.num_train_steps)

    # -------------------- 6. 训练循环 --------------------
    # 论文设定：使用 GT label 训练 50 个 epoch，取验证集最佳 acc/og3d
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

            # 前向 + 损失计算
            result, losses = model(batch, compute_loss=True)
            losses['total'].backward()

            # cosine lr decay + warmup
            global_step += 1
            lr_decay_rate = get_lr_sched_decay_rate(global_step, opts)
            for kp, param_group in enumerate(optimizer.param_groups):
                param_group['lr'] = lr_this_step = init_lrs[kp] * lr_decay_rate
            TB_LOGGER.add_scalar('lr', lr_this_step, global_step)

            loss_dict = {'loss/%s' % lk: lv.data.item() for lk, lv in losses.items()}
            for lk, lv in loss_dict.items():
                avg_metrics[lk].update(lv, n=batch_size)
            TB_LOGGER.log_scalar_dict(loss_dict)
            TB_LOGGER.step()

            # 梯度裁剪（防止训练不稳定）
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

        # 验证 + 保存最佳模型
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
    验证函数。
    计算验证集上的各项指标，主要指标为 acc/og3d（3D 目标定位 Acc@1）。
    """
    model.eval()

    output_attentions = False

    avg_metrics = defaultdict(AverageMeter)
    out_preds = {}
    for ib, batch in enumerate(val_dataloader):
        batch_size = len(batch['scan_ids'])
        result, losses = model(
            batch, compute_loss=True, is_test=True,
            output_attentions=output_attentions,
            output_hidden_states=False,
        )

        loss_dict = {'loss/%s' % lk: lv.data.item() for lk, lv in losses.items()}
        for lk, lv in loss_dict.items():
            avg_metrics[lk].update(lv, n=batch_size)

        # 主要指标: 3D 目标定位准确率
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
        if model_cfg.losses.obj3d_clf > 0:
            obj3d_clf_preds = torch.argmax(result['obj3d_clf_logits'], dim=2).cpu()
            avg_metrics['acc/obj3d_clf'].update(
                (obj3d_clf_preds[batch['obj_masks']] == batch['obj_classes'][batch['obj_masks']]).float().mean().item(),
                n=batch['obj_masks'].sum().item()
            )
        if model_cfg.losses.obj3d_clf_pre > 0:
            obj3d_clf_preds = torch.argmax(result['obj3d_clf_pre_logits'], dim=2).cpu()
            avg_metrics['acc/obj3d_clf_pre'].update(
                (obj3d_clf_preds[batch['obj_masks']] == batch['obj_classes'][batch['obj_masks']]).float().mean().item(),
                n=batch['obj_masks'].sum().item()
            )
        if model_cfg.losses.txt_clf > 0:
            txt_clf_preds = torch.argmax(result['txt_clf_logits'], dim=1).cpu()
            avg_metrics['acc/txt_clf'].update(
                (txt_clf_preds == batch['tgt_obj_classes']).float().mean().item(),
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
