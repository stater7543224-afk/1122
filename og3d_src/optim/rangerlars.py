"""
RangerLars 优化器：RAdam + LARS + Lookahead 的三重组合。
参考：
- Lookahead: https://github.com/lonePatient/lookahead_pytorch/blob/master/optimizer.py
- RAdam + LARS: https://gist.github.com/redknightlois/c4023d393eb8f92bb44b2ab582d7ec20

核心思想：将 Ralamb（RAdam + LARS）作为基础优化器，再外包 Lookahead 慢权重同步，
实现"快权重探索 + 慢权重收敛"的双重机制。
"""
from .lookahead import Lookahead
from .ralamb import Ralamb


def RangerLars(params, alpha=0.5, k=6, *args, **kwargs):
    """
    创建 RangerLars 优化器 = Lookahead(Ralamb(params))。
    Args:
        alpha: Lookahead 慢权重插值系数
        k: 每 k 步同步一次慢权重
    """
    ralamb = Ralamb(params, *args, **kwargs)
    return Lookahead(ralamb, alpha, k)
