# -*- coding: utf-8 -*-
"""Стабилизация: 3 сида LGBM + подбор оператора ансамбля с BERT."""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.stdout.reconfigure(encoding='utf-8')
from train_model import fit_text_enc, make_X, macro_f1_from_answers, TEXT_ENC
from make_answer import V_THR

train = pd.read_pickle('candidates_train.pkl')
val = pd.read_pickle('candidates_val.pkl')
val_raw = pd.read_csv('data/val.csv', dtype={'chat_id': str})
bert_val = pd.read_pickle('bert_probs_val.pkl')

encs = {c: fit_text_enc(train, c) for c in TEXT_ENC}
Xtr = make_X(train, encs)
ytr = (train.span == train.target).astype(int)
Xva = make_X(val, encs)

seeds = [42, 123, 777]
lg_all = []
for s in seeds:
    m = lgb.LGBMClassifier(
        n_estimators=1200, learning_rate=0.04, num_leaves=63,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
        min_child_samples=40, reg_alpha=0.5, reg_lambda=1.0,
        scale_pos_weight=2.0, random_state=s, n_jobs=-1, verbose=-1)
    m.fit(Xtr, ytr, eval_set=[(Xva, (val.span == val.target).astype(int))],
          eval_metric='binary_logloss', callbacks=[lgb.early_stopping(80, verbose=False)])
    lg_all.append(m.predict_proba(Xva)[:, 1])
lg = np.mean(lg_all, axis=0)

v = val.copy()
v['lg'] = lg
bv = bert_val[['chat_id', 'mi', 'start', 'end', 'span', 'bprob']]
v = v.merge(bv, on=['chat_id', 'mi', 'start', 'end', 'span'], how='left')
v['bprob'] = v['bprob'].fillna(0.5)

vert_map = val_raw.set_index('chat_id')['vertical'].to_dict()
groups = []
for cid, g in v.groupby('chat_id', sort=False):
    groups.append((cid, g['value'].to_numpy(), g['span'].tolist(),
                   g['lg'].to_numpy(), g['bprob'].to_numpy(), vert_map[cid]))


def combine(lg_, bp_, op, w):
    if op == 'mean':
        return w * lg_ + (1 - w) * bp_
    if op == 'max':
        return np.maximum(lg_, bp_)
    if op == 'noisy_or':
        return 1 - (1 - lg_) * (1 - bp_)
    if op == 'lg_only':
        return lg_
    return bp_


def answers(groups, op, w, thr, thr_v=None):
    ans = {}
    for cid, values, spans, lg_, bp_, vert in groups:
        s = combine(lg_, bp_, op, w)
        tv = (thr_v or {}).get(vert, thr)
        i = int(np.argmax(s))
        ans[cid] = spans[i] if s[i] >= tv else 'NONE'
    return ans


results = []
for op in ['mean', 'max', 'noisy_or', 'lg_only', 'bert_only']:
    ws = [0.5] if op in ('max', 'noisy_or') else ([0.5] if op == 'mean' else [1.0 if op == 'lg_only' else 0.0])
    if op == 'mean':
        ws = [0.3, 0.5, 0.7]
    best = (None, -1, None)
    for w in ws:
        for thr in np.arange(0.25, 0.90, 0.02):
            ans = answers(groups, op, w, thr)
            m, f1s, _ = macro_f1_from_answers(ans, val_raw)
            if m > best[1]:
                best = (thr, m, f1s)
    thr, m, f1s = best
    print(f'{op} w={ws}: thr={thr:.2f} macro={m:.4f} ' +
          ' '.join(f'{k}={x:.3f}' for k, x in f1s.items()))
    results.append((op, best))

# лучший оператор: по-вертикальные пороги
op, (thr, m, f1s) = max(results, key=lambda r: r[1][1])
w = 0.5
print(f'\nпо-вертикальные пороги для {op}:')
thr_v = {}
for vert in ['Goods', 'Transport', 'Realty', 'Services']:
    gsub = [g_ for g_ in groups if g_[5] == vert]
    bb = (None, -1)
    from collections import Counter
    for t in np.arange(0.25, 0.92, 0.02):
        ans = answers(gsub, op, w, t)
        st = Counter()
        for cid, p in ans.items():
            tt = val_raw.set_index('chat_id').target.get(cid, 'NONE')
            if p != 'NONE':
                st['P'] += 1
            if tt != 'NONE':
                st['T'] += 1
            if p != 'NONE' and tt != 'NONE' and p == tt:
                st['C'] += 1
        f1 = 2 * st['C'] / (st['P'] + st['T']) if st['P'] + st['T'] else 0
        if f1 > bb[1]:
            bb = (t, f1)
    thr_v[vert] = bb[0]
    print(f'  {vert}: thr={bb[0]:.2f} f1={bb[1]:.4f}')
ans = answers(groups, op, w, thr, thr_v=thr_v)
m, f1s, _ = macro_f1_from_answers(ans, val_raw)
print(f'ИТОГ {op} по-вертикально: macro={m:.4f} ' +
      ' '.join(f'{k}={x:.3f}' for k, x in f1s.items()))
print('thr_v =', thr_v)
