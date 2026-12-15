# -*- coding: utf-8 -*-
"""Обучение BIO-таггера цен на rubert-tiny2 (CPU)."""
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

torch.set_num_threads(max(1, os.cpu_count() - 1))
sys.stdout.reconfigure(encoding='utf-8')

MODEL_NAME = 'cointegrated/rubert-tiny2'
MAX_LEN = 320
LABELS = ['O', 'B', 'I']
LB = {'O': 0, 'B': 1, 'I': 2}

PLACEHOLDER_RE = re.compile(r'<[A-Z]+-?#?\d*>')


def find_gold_positions(target, text):
    """Все позиции таргета в тексте с границами (не внутри слова/числа)."""
    out = []
    start = 0
    while True:
        p = text.find(target, start)
        if p < 0:
            break
        pre = text[p - 1:p]
        post = text[p + len(target):p + len(target) + 1]
        ok_pre = not (pre.isdigit() or pre.isalpha() or pre == '.')
        ok_post = not (post.isdigit() or post.isalpha())
        if ok_pre and ok_post:
            out.append((p, p + len(target)))
        start = p + 1
    return out


def encode_dialog(msgs, tok, target=None):
    """Собирает вход для модели.

    Возвращает (ids, labels, offsets, pieces_meta).
    pieces_meta: (msg_idx, text_start_global, piece_end_global, side).
    """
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
    gold_global = []
    if target is not None:
        for p in pieces:
            if p['side'] != 'B':
                continue
            text = msgs[p['mi']]['text'] or ''
            spans = find_gold_positions(target, text)
            if not spans:
                q = text.find(target)
                if q >= 0:
                    spans = [(q, q + len(target))]
            for s, e in spans:
                gold_global.append((p['text_start'] + s, p['text_start'] + e))
    enc = tok(full, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
    ids = enc['input_ids']
    offs = enc['offset_mapping']
    labels = [LB['O']] * len(ids)
    for i, (a, b) in enumerate(offs):
        if b <= a:
            continue
        in_gold = any(ga < b and ge > a for ga, ge in gold_global)
        if not in_gold:
            continue
        prev_overlap = any(ga < a and ge > a for ga, ge in gold_global)
        labels[i] = LB['I'] if prev_overlap else LB['B']
    meta = [(p['mi'], p['text_start'], p['start'] + len(p['piece']), p['side']) for p in pieces]
    return ids, labels, offs, meta


def build_dataset(df, tok, with_labels=True):
    data = []
    for _, row in df.iterrows():
        msgs = json.loads(row.payload)
        if with_labels:
            tgt = row.target if row.target != 'NONE' else None
        else:
            tgt = None
        ids, labels, offs, meta = encode_dialog(msgs, tok, target=tgt)
        data.append({
            'chat_id': row.chat_id,
            'vertical': row.vertical,
            'ids': ids,
            'labels': labels,
            'meta': meta,
            'msgs': msgs,
        })
    return data


def train():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    df = pd.read_csv('data/train.csv', dtype={'chat_id': str})
    t0 = time.time()
    data = build_dataset(df, tok, with_labels=True)
    print(f'dataset built in {time.time()-t0:.1f}s, n={len(data)}')

    n_price = sum(l in (1, 2) for d in data for l in d['labels'])
    n_all = sum(len(d['labels']) for d in data)
    print(f'price tokens: {n_price}/{n_all}')

    model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME, num_labels=3,
                                                            ignore_mismatched_sizes=True)
    dev = 'cpu'
    model.to(dev)

    EPOCHS = 3
    BS = 16
    LR = 3e-4
    # сортируем по длине для эффективных батчей, перемешиваем внутри ведер
    data.sort(key=lambda d: len(d['ids']))
    random.seed(42)
    BUCKET = BS * 24
    bucketed = []
    for i in range(0, len(data), BUCKET):
        b = data[i:i + BUCKET]
        random.shuffle(b)
        bucketed.extend(b)
    data = bucketed

    steps_per_epoch = math.ceil(len(data) / BS)
    total_steps = steps_per_epoch * EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)
    loss_f = nn.CrossEntropyLoss(ignore_index=-100, weight=torch.tensor([0.2, 1.6, 1.2]))

    pad_id = tok.pad_token_id
    step = 0
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        tot_loss, nb = 0.0, 0
        for i in range(0, len(data), BS):
            batch = data[i:i + BS]
            mx = max(len(b['ids']) for b in batch)
            input_ids = torch.full((len(batch), mx), pad_id, dtype=torch.long)
            att = torch.zeros((len(batch), mx), dtype=torch.long)
            lab = torch.full((len(batch), mx), -100, dtype=torch.long)
            for j, b in enumerate(batch):
                L = len(b['ids'])
                input_ids[j, :L] = torch.tensor(b['ids'])
                att[j, :L] = 1
                lab[j, :L] = torch.tensor(b['labels'])
            out = model(input_ids=input_ids, attention_mask=att, labels=None)
            logits = out.logits
            loss = loss_f(logits.view(-1, 3), lab.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tot_loss += loss.item()
            nb += 1
            step += 1
            if step % 100 == 0:
                print(f'ep{ep} step {step}/{total_steps} loss={tot_loss/nb:.4f} '
                      f'({time.time()-t0:.0f}s)', flush=True)
                tot_loss, nb = 0.0, 0
        print(f'== epoch {ep} done, time {time.time()-t0:.0f}s', flush=True)
        model.save_pretrained(f'bert_model_ep{ep}')
        tok.save_pretrained(f'bert_model_ep{ep}')
    print('training finished', time.time() - t0)


if __name__ == '__main__':
    train()
