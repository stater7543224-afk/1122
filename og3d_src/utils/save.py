"""
Copyright (c) Microsoft Corporation.
Licensed under the MIT license.

模型保存和训练元数据保存工具
"""
import json
import os
import torch


def save_training_meta(args):
    """保存训练配置到输出目录"""
    os.makedirs(os.path.join(args.output_dir, 'logs'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'ckpts'), exist_ok=True)

    with open(os.path.join(args.output_dir, 'logs', 'config.json'), 'w') as writer:
        json.dump(vars(args), writer, indent=4)


class ModelSaver(object):
    """模型检查点保存器，支持按 epoch 保存和清理旧模型"""

    def __init__(self, output_dir, prefix='model_epoch', suffix='pt'):
        self.output_dir = output_dir
        self.prefix = prefix
        self.suffix = suffix

    def save(self, model, epoch, optimizer=None, save_latest_optim=False):
        """
        保存模型权重（和可选的优化器状态）。
        自动处理 DataParallel/DDP 的 'module.' 前缀。
        """
        output_model_file = os.path.join(self.output_dir,
                                         f"{self.prefix}_{epoch}.{self.suffix}")
        state_dict = {}
        for k, v in model.state_dict().items():
            if k.startswith('module.'):
                k = k[7:]
            if isinstance(v, torch.Tensor):
                state_dict[k] = v.cpu()
            else:
                state_dict[k] = v
        torch.save(state_dict, output_model_file)
        if optimizer is not None:
            dump = {'epoch': epoch, 'optimizer': optimizer.state_dict()}
            if save_latest_optim:
                torch.save(dump, f'{self.output_dir}/train_state_lastest.pt')
            else:
                torch.save(dump, f'{self.output_dir}/train_state_{epoch}.pt')
        return output_model_file

    def remove_previous_models(self, cur_epoch):
        """删除除当前 epoch 外的所有旧模型文件"""
        for saved_model_name in os.listdir(self.output_dir):
            if saved_model_name.startswith(self.prefix):
                saved_model_epoch = int(os.path.splitext(saved_model_name)[0].split('_')[-1])
                if saved_model_epoch != cur_epoch:
                    os.remove(os.path.join(self.output_dir, saved_model_name))

