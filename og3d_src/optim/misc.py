"""
优化器构建工具
"""
from torch.optim import Adam, Adamax

from .adamw import AdamW
from .rangerlars import RangerLars


def build_optimizer(model, opts):
    """
    构建优化器，支持按参数类型设置不同学习率。
    参数分组规则：
    - bias 和 LayerNorm 不使用 weight decay
    - obj_encoder 和 txt_encoder 可使用独立的学习率倍数
    """
    param_optimizer = list(model.named_parameters())
    no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
    obj_enc_params, txt_enc_params, other_params = {}, {}, {}
    for n, p in param_optimizer:
        if not p.requires_grad:
            continue
        if 'obj_encoder' in n:
            obj_enc_params[n] = p
        elif 'txt_encoder' in n:
            txt_enc_params[n] = p
        else:
            other_params[n] = p

    optimizer_grouped_parameters = []
    init_lrs = []
    for ptype, pdict in [('obj', obj_enc_params), ('txt', txt_enc_params), ('others', other_params)]:
        if len(pdict) == 0:
            continue
        init_lr = opts.learning_rate
        if ptype == 'obj':
            init_lr = init_lr * getattr(opts, 'obj_encoder_lr_multi', 1)
        elif ptype == 'txt':
            init_lr = init_lr * getattr(opts, 'txt_encoder_lr_multi', 1)
        # 每组分为带 weight decay 和不带 weight decay 的两个子组
        optimizer_grouped_parameters.extend([
            {'params': [p for n, p in pdict.items() if not any(nd in n for nd in no_decay)],
             'weight_decay': opts.weight_decay, 'lr': init_lr},
            {'params': [p for n, p in pdict.items() if any(nd in n for nd in no_decay)],
             'weight_decay': 0.0, 'lr': init_lr}
        ])
        init_lrs.extend([init_lr] * 2)

    if opts.optim == 'adam':
        OptimCls = Adam
    elif opts.optim == 'adamax':
        OptimCls = Adamax
    elif opts.optim == 'adamw':
        OptimCls = AdamW
    elif opts.optim == 'rangerlars':
        OptimCls = RangerLars
    else:
        raise ValueError('invalid optimizer')
    optimizer = OptimCls(optimizer_grouped_parameters,
                         lr=opts.learning_rate, betas=opts.betas)
    return optimizer, init_lrs
