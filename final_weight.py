# -*- coding: utf-8 -*-
"""Финальная проверка веса w в ансамбле на val (с 3 сидами LGBM)."""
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

encs = {c: fit_text_enc(train, c) for c in TEXT_ENC}
Xtr = make_X(train, encs)
ytr = (train.span == train.target).astype(int)
Xva = make_X(val, encs)

lg_all = []
for s in [42, 123, 777]:
    m = lgb.LGBMClassifier(
        n_estimators=1200, learning_rate=0.04, num_leaves=63,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
        min_child_samples=40, reg_alpha=0.5, reg_lambda=1.0,
        scale_pos_weight=2.0, random_state=s, n_jobs=-1, verbose=-1)
    m.fit(Xtr, ytr)
    lg_all.append(m.predict_proba(Xva)[:, 1])
lg = np.mean(lg_all, axis=0)

v = val.copy()
v['lg'] = lg
bv = bert_val[['chat_id', 'mi', 'start', 'end', 'span', 'bprob']]
v = v.merge(bv, on=['chat_id', 'mi', 'start', 'end', 'span'], how='left')
v['bprob'] = v['bprob'].fillna(0.5)

groups = [(cid, g['value'].to_numpy(), g['span'].tolist(),
           g['lg'].to_numpy(), g['bprob'].to_numpy())
          for cid, g in v.groupby('chat_id', sort=False)]

for w in [0.3, 0.4, 0.5, 0.6, 0.7]:
    best = (None, -1, None)
    for thr in np.arange(0.35, 0.80, 0.02):
        ans = {}
        for cid, values, spans, lg_, bp_ in groups:
            s = w * lg_ + (1 - w) * bp_
            i = int(np.argmax(s))
            ans[cid] = spans[i] if s[i] >= thr else 'NONE'
        m, f1s, _ = macro_f1_from_answers(ans, val_raw)
        if m > best[1]:
            best = (thr, m, f1s)
    thr, m, f1s = best
    print(f'w={w}: thr={thr:.2f} macro={m:.4f} ' +
          ' '.join(f'{k}={x:.3f}' for k, x in f1s.items()))
