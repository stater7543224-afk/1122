import os
import json
import jsonlines
import numpy as np
from easydict import EasyDict

import torch
import torch.nn as nn


class GloveGRUEncoder(nn.Module):
    """
    基于 GloVe 词向量 + GRU 的文本编码器。
    加载预训练 GloVe 词向量查表得到词嵌入，再通过 GRU 编码序列。
    """

    def __init__(self, hidden_size, num_layers):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        anno_dir = '/home/shichen/scratch/datasets/referit3d/annotations/glove_tokenized'
        word_embeds = torch.from_numpy(
            np.load(os.path.join(anno_dir, 'nr3d_vocab_embeds.npy'))
        )
        self.register_buffer('word_embeds', word_embeds)
        self.gru = nn.GRU(
            input_size=300, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, bidirectional=False, dropout=0
        )

    def forward(self, txt_ids, txt_masks):
        """通过词向量查表和 GRU 编码文本"""
        txt_embeds = self.word_embeds[txt_ids]
        h_0 = torch.zeros((self.num_layers, txt_ids.size(0), self.hidden_size)).to(txt_ids.device)
        txt_embeds, _ = self.gru(txt_embeds, h_0)
        return EasyDict({
            'last_hidden_state': txt_embeds,
        })


def prepare_glove_tokenized_data():
    """
    将 BERT tokenized 的标注数据转换为 GloVe tokenized 格式。
    读取词汇表，从 GloVe 预训练向量中提取对应词向量保存为 .npy 文件。
    """
    import collections

    anno_dir = '/home/shichen/scratch/datasets/referit3d/annotations'
    dataset = 'nr3d'
    outdir = os.path.join(anno_dir, 'glove_tokenized')
    os.makedirs(outdir, exist_ok=True)

    data = []
    vocab = collections.Counter()
    with jsonlines.open(os.path.join(anno_dir, 'bert_tokenized', '%s.jsonl' % dataset), 'r') as f:
        for x in f:
            data.append(x)
            for w in x['tokens']:
                vocab[w] += 1
    print(len(vocab))

    word2vec = {}
    with open('/home/shichen/scratch/datasets/pretrained/wordvecs/glove.42B.300d.txt', 'r') as f:
        for line in f:
            tokens = line.strip().split()
            if tokens[0] in vocab:
                word2vec[tokens[0]] = np.array([float(x) for x in tokens[1:]], dtype=np.float32)

    int2word = ['unk']
    for w, c in vocab.most_common():
        if w in word2vec:
            int2word.append(w)
    print(len(int2word))
    json.dump(int2word, open(os.path.join(outdir, f'{dataset}_vocab.json'), 'w'), indent=2)

    word_embeds = [np.zeros(300, dtype=np.float32)]
    for w in int2word[1:]:
        word_embeds.append(word2vec[w])
    np.save(os.path.join(outdir, f'{dataset}_vocab_embeds.npy'), word_embeds)

    word2int = {w: i for i, w in enumerate(int2word)}
    with jsonlines.open(os.path.join(outdir, f'{dataset}.jsonl'), 'w') as outf:
        for x in data:
            x['enc_tokens'] = [word2int.get(w, 0) for w in x['tokens']]
            outf.write(x)


if __name__ == '__main__':
    # prepare_glove_tokenized_data()
    pass