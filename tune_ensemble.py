# -*- coding: utf-8 -*-
"""Тонкая настройка ансамбля: веса, пороги (глобальные и по вертикалям)."""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.stdout.reconfigure(encoding='utf-8')
from train_model import fit_text_enc, make_X, macro_f1_from_answers, TEXT_ENC

train = pd.read_pickle('candidates_train.pkl')
val = pd.read_pickle('candidates_val.pkl')
val_raw = pd.read_csv('data/val.csv', dtype={'chat_id': str})
bert_val = pd.read_pickle('bert_probs_val.pkl')

pos_dialogs = set(train.loc[train.span == train.target, 'chat_id'])
none_dialogs = set(train.loc[train.target == 'NONE', 'chat_id'])
train_f = train[train.chat_id.isin(pos_dialogs | none_dialogs)].reset_index(drop=True)
USE_FILTER = False
if USE_FILTER:
    train = train_f

encs = {c: fit_text_enc(train, c) for c in TEXT_ENC}
Xtr = make_X(train, encs)
ytr = (train.span == train.target).astype(int)
Xva = make_X(val, encs)

model = lgb.LGBMClassifier(
    n_estimators=1200, learning_rate=0.04, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
    min_child_samples=40, reg_alpha=0.5, reg_lambda=1.0,
    scale_pos_weight=2.0, random_state=42, n_jobs=-1, verbose=-1)
model.fit(Xtr, ytr, eval_set=[(Xva, (val.span == val.target).astype(int))],
          eval_metric='binary_logloss', callbacks=[lgb.early_stopping(80, verbose=False)])

lg = model.predict_proba(Xva)[:, 1]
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


def answers_from(groups, w, thr, thr_v=None, strategy='argmax'):
    ans = {}
    for cid, values, spans, lg_, bp_, vert in groups:
        s = w * lg_ + (1 - w) * bp_
        tv = (thr_v or {}).get(vert, thr)
        ok = s >= tv
        if not ok.any():
            ans[cid] = 'NONE'
        elif strategy == 'max_value':
            ans[cid] = spans[int(np.argmax(np.where(ok, values, -1)))]
        else:
            ans[cid] = spans[int(np.argmax(s))]
    return ans


print('--- вес x порог (стратегия argmax) ---')
best = (None, -1, None)
for w in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    for thr in np.arange(0.30, 0.80, 0.02):
        ans = answers_from(groups, w, thr)
        m, f1s, _ = macro_f1_from_answers(ans, val_raw)
        if m > best[1]:
            best = (w, thr, m, f1s)
w, thr, m, f1s = best
print(f'best w={w} thr={thr:.2f} macro={m:.4f} ' +
      ' '.join(f'{k}={x:.3f}' for k, x in f1s.items()))

print('--- max_value для лучшего веса ---')
best2 = (None, -1, None)
for thr in np.arange(0.30, 0.85, 0.02):
    ans = answers_from(groups, w, thr, strategy='max_value')
    m, f1s, _ = macro_f1_from_answers(ans, val_raw)
    if m > best2[1]:
        best2 = (thr, m, f1s)
print(f'max_value: thr={best2[0]:.2f} macro={best2[1]:.4f} ' +
      ' '.join(f'{k}={x:.3f}' for k, x in best2[2].items()))

print('--- по-вертикальные пороги при argmax ---')
VERTS = ['Goods', 'Transport', 'Realty', 'Services']
thr_v = {}
for vert in VERTS:
    gsub = [g_ for g_ in groups if g_[5] == vert]
    bb = (None, -1)
    for t in np.arange(0.30, 0.85, 0.02):
        ans = answers_from(gsub, w, t)
        # локальная f1 по вертикали
        from collections import Counter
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
ans = answers_from(groups, w, thr, thr_v=thr_v)
m, f1s, _ = macro_f1_from_answers(ans, val_raw)
print(f'итог по-вертикально: macro={m:.4f} ' +
      ' '.join(f'{k}={x:.3f}' for k, x in f1s.items()))
