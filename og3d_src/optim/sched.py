"""
学习率调度工具
"""
import math


def noam_schedule(step, warmup_step=4000):
    """Noam 学习率调度（Transformer 原版 schedule）"""
    if step <= warmup_step:
        return step / warmup_step
    return (warmup_step ** 0.5) * (step ** -0.5)


def warmup_linear(step, warmup_step, tot_step):
    """线性 warmup + 线性衰减（BERT schedule）"""
    if step < warmup_step:
        return step / warmup_step
    return max(0, (tot_step - step) / (tot_step - warmup_step))


def warmup_cosine(step, warmup_step, tot_step):
    """线性 warmup + 余弦衰减"""
    if step < warmup_step:
        return step / warmup_step
    return 0.5 * (1 + math.cos((step - warmup_step) / (tot_step - warmup_step) * math.pi))


def get_lr_sched(global_step, opts):
    """根据全局步数计算当前学习率"""
    if opts.lr_decay == 'linear':
        lr_decay_fn = warmup_linear
    elif opts.lr_decay == 'cosine':
        lr_decay_fn = warmup_cosine

    lr_this_step = opts.learning_rate * lr_decay_fn(
        global_step, opts.warmup_steps, opts.num_train_steps)
    if lr_this_step <= 0:
        lr_this_step = 1e-8
    return lr_this_step


def get_lr_sched_decay_rate(global_step, opts):
    """返回学习率衰减率（用于按比例调整各参数组的 LR）"""
    if opts.lr_decay == 'linear':
        lr_decay_fn = warmup_linear
    elif opts.lr_decay == 'cosine':
        lr_decay_fn = warmup_cosine

    lr_decay_rate = lr_decay_fn(global_step, opts.warmup_steps, opts.num_train_steps)
    lr_decay_rate = max(lr_decay_rate, 1e-5)
    return lr_decay_rate
