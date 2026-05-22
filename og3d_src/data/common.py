import torch
from einops import repeat


def gen_seq_masks(seq_lens, max_len=None):
    """
    根据序列长度生成布尔掩码，标记有效位置（True=有效，False=填充）。

    Args:
        seq_lens: (N,) 每个序列的实际长度
    Returns:
        masks: (N, L) 布尔张量，padding 位置为 False
    """
    if max_len is None:
        max_len = max(seq_lens)
    batch_size = len(seq_lens)
    seq_masks = repeat(torch.arange(max_len).long(), 'l -> b l', b=batch_size)
    seq_masks = seq_masks < seq_lens.unsqueeze(1)
    return seq_masks


def pad_tensors(tensors, lens=None, pad=0, pad_ori_data=False):
    """
    将变长张量列表填充为定长 batch 张量。

    支持带尾部维度的多维张量。可选 pad_ori_data 将原始数据循环填充到剩余位置（用于点云数据）。

    Args:
        tensors: [B] 每个元素是 [T, ...] 的张量
        lens: 每个张量的长度，None 则自动推断
        pad: 填充值
        pad_ori_data: 是否用原始数据循环填充剩余空间
    Returns:
        output: (B, max_len, ...) 填充后的 batch 张量
    """
    if lens is None:
        lens = [t.size(0) for t in tensors]
    max_len = max(lens)
    bs = len(tensors)
    hid = list(tensors[0].size()[1:])
    size = [bs, max_len] + hid

    dtype = tensors[0].dtype
    output = torch.zeros(*size, dtype=dtype)
    if pad:
        output.data.fill_(pad)
    for i, (t, l) in enumerate(zip(tensors, lens)):
        output.data[i, :l, ...] = t.data
        if pad_ori_data:
            rt = (max_len - l) // l + 1
            for j in range(rt):
                s = l + j * l
                e = min(s + l, max_len)
                output.data[i, s: e] = t.data[:e - s]
    return output

