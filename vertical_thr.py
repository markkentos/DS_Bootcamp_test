# -*- coding: utf-8 -*-
"""Проверка порогов по вертикалям для LightGBM на val."""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.stdout.reconfigure(encoding='utf-8')
from train_model import fit_text_enc, make_X, macro_f1_from_answers, TEXT_ENC

train = pd.read_pickle('candidates_train.pkl')
val = pd.read_pickle('candidates_val.pkl')
val_raw = pd.read_csv('data/val.csv', dtype={'chat_id': str})

pos_dialogs = set(train.loc[train.span == train.target, 'chat_id'])
none_dialogs = set(train.loc[train.target == 'NONE', 'chat_id'])
train = train[train.chat_id.isin(pos_dialogs | none_dialogs)].reset_index(drop=True)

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

probs = model.predict_proba(Xva)[:, 1]
v = val.copy()
v['prob'] = probs
groups = [(cid, g['value'].to_numpy(), g['prob'].to_numpy(), g['span'].tolist(),
           g['vertical'].iloc[0])
          for cid, g in v.groupby('chat_id', sort=False)]


def macro_f1(ans):
    from collections import Counter
    stats = {x: Counter() for x in ['Goods', 'Transport', 'Realty', 'Services']}
    for cid, p in ans.items():
        t = val_raw.set_index('chat_id').target.get(cid, 'NONE')
        st = stats[vert_map[cid]]
        if p != 'NONE':
            st['P'] += 1
        if t != 'NONE':
            st['T'] += 1
        if p != 'NONE' and t != 'NONE' and p == t:
            st['C'] += 1
    f1s = {x: (2 * s['C'] / (s['P'] + s['T']) if s['P'] + s['T'] else 0) for x, s in stats.items()}
    return sum(f1s.values()) / 4, f1s


vert_map = val_raw.set_index('chat_id')['vertical'].to_dict()

# единый порог
best = (None, -1)
for thr in np.arange(0.20, 0.80, 0.02):
    ans = {}
    for cid, values, p, spans, vert in groups:
        ok = p >= thr
        ans[cid] = spans[int(np.argmax(np.where(ok, values, -1)))] if ok.any() else 'NONE'
    m, f1s = macro_f1(ans)
    if m > best[1]:
        best = (thr, m, f1s)
print(f'единый thr: {best[0]:.2f} macro={best[1]:.4f} ' +
      ' '.join(f'{k}={x:.3f}' for k, x in best[2].items()))

# по-вертикальный
grid = np.arange(0.20, 0.80, 0.02)
best_v = {x: (None, -1) for x in ['Goods', 'Transport', 'Realty', 'Services']}
for thr in grid:
    ans = {}
    for cid, values, p, spans, vert in groups:
        ok = p >= thr
        ans[cid] = spans[int(np.argmax(np.where(ok, values, -1)))] if ok.any() else 'NONE'
    for x in best_v:
        sub = {cid: p_ for cid, p_ in ans.items() if vert_map[cid] == x}
        from collections import Counter
        st = Counter()
        for cid, p_ in sub.items():
            t = val_raw.set_index('chat_id').target.get(cid, 'NONE')
            if p_ != 'NONE':
                st['P'] += 1
            if t != 'NONE':
                st['T'] += 1
            if p_ != 'NONE' and t != 'NONE' and p_ == t:
                st['C'] += 1
        f1 = 2 * st['C'] / (st['P'] + st['T']) if st['P'] + st['T'] else 0
        if f1 > best_v[x][1]:
            best_v[x] = (thr, f1)
print('по-вертикальные пороги:')
for x, (thr, f1) in best_v.items():
    print(f'  {x}: thr={thr:.2f} f1={f1:.4f}')
avg = sum(f for _, f in best_v.values()) / 4
print(f'macro (по-вертикально): {avg:.4f}')
