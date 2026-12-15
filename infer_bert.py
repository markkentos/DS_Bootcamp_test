# -*- coding: utf-8 -*-
"""Инференс BIO-таггера: оценка регэксп-кандидатов контекстом модели."""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

torch.set_num_threads(max(1, __import__('os').cpu_count() - 1))
sys.stdout.reconfigure(encoding='utf-8')
from pricelib import find_candidates

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else 'bert_model_ep2'
MAX_LEN = 320


def encode_full(msgs, tok):
    """Диалог -> глобальный текст + мета сообщений."""
    pieces = []
    pos = 0
    for mi, m in enumerate(msgs):
        side = 'S' if m['side'] else 'B'
        text = (m['text'] or '')
        piece = f'{side}: {text}\n'
        pieces.append({'piece': piece, 'side': side, 'start': pos, 'mi': mi,
                       'text_start': pos + 3})
        pos += len(piece)
    full = ''.join(p['piece'] for p in pieces)
    meta = [(p['mi'], p['text_start'], p['start'] + len(p['piece']), p['side']) for p in pieces]
    return full, meta


def predict_logits(model, tok, full, window):
    """Логиты для окна [window] глобального текста."""
    chunk = full[window[0]:window[1]]
    enc = tok(chunk, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
    ids = torch.tensor([enc['input_ids']])
    att = torch.tensor([[1] * len(enc['input_ids'])])
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=att)
    probs = torch.softmax(out.logits[0], dim=-1).numpy()
    offs = enc['offset_mapping']
    return probs, offs, window[0]


def score_candidates(model, tok, msgs, buyer_cands):
    """buyer_cands: список (mi, start, end, span, value) в координатах текста сообщения."""
    full, meta = encode_full(msgs, tok)
    n = len(full)
    windows = [(0, min(n, 20000))]
    if n > 600:  # длинный диалог — добавляем хвостовое окно
        windows.append((max(0, n - 550), n))
    # вероятности «цена» для каждого символа
    char_price = np.zeros(n + 1)
    char_any = np.zeros(n + 1)
    for w in windows:
        probs, offs, base = predict_logits(model, tok, full, w)
        for i, (a, b) in enumerate(offs):
            if b <= a:
                continue
            ga, gb = base + a, base + b
            p_price = float(probs[i, 1] + probs[i, 2])
            char_price[ga:gb] = np.maximum(char_price[ga:gb], p_price)
            char_any[ga:gb] = 1.0
    res = []
    for mi, s, e, span, value in buyer_cands:
        # глобальные координаты: ищем мета сообщения
        gstart = gend = None
        for m_mi, ts, te, side in meta:
            if m_mi == mi and side == 'B':
                gstart = ts + s
                gend = ts + e
                break
        if gstart is None:
            res.append((mi, s, e, span, value, 0.5, 0.0))
            continue
        seg = char_price[gstart:gend]
        cov = char_any[gstart:gend]
        if cov.sum() == 0:
            res.append((mi, s, e, span, value, 0.5, 0.0))
            continue
        prob = float(seg[cov > 0].mean())
        res.append((mi, s, e, span, value, prob, float(cov.mean())))
    return res


def run_split(name):
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
    model.eval()
    df = pd.read_csv(f'data/{name}.csv', dtype={'chat_id': str})
    out = []
    t0 = time.time()
    for k, (_, row) in enumerate(df.iterrows()):
        msgs = json.loads(row.payload)
        cands = []
        for mi, m in enumerate(msgs):
            if m['side']:
                continue
            for c in find_candidates(m['text']):
                cands.append((mi, c['start'], c['end'], c['span'], c['value']))
        if cands:
            scored = score_candidates(model, tok, msgs, cands)
        else:
            scored = []
        for mi, s, e, span, value, prob, cov in scored:
            out.append({'chat_id': row.chat_id, 'vertical': row.vertical, 'mi': mi,
                        'start': s, 'end': e, 'span': span, 'value': value,
                        'bprob': prob, 'bcov': cov})
        if (k + 1) % 500 == 0:
            print(f'{name}: {k+1}/{len(df)} ({time.time()-t0:.0f}s)', flush=True)
    pd.DataFrame(out).to_pickle(f'bert_probs_{name}.pkl')
    print(name, 'done', time.time() - t0)


if __name__ == '__main__':
    run_split('val')
    run_split('test')
