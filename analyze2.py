# -*- coding: utf-8 -*-
"""Анализ ошибок на val при стратегии max_value_pass."""
import sys, json, random
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.stdout.reconfigure(encoding='utf-8')
from train_model import fit_text_enc, make_X, macro_f1_from_answers, TEXT_ENC
from pricelib import find_candidates

train = pd.read_pickle('candidates_train.pkl')
val = pd.read_pickle('candidates_val.pkl')
val_raw = pd.read_csv('data/val.csv', dtype={'chat_id': str})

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
v = val.copy(); v['prob'] = probs
THR = 0.54
ans = {}
prob_by_chat = {}
for cid, g in v.groupby('chat_id', sort=False):
    ok = g[g['prob'] >= THR]
    ans[cid] = ok.sort_values('value').iloc[-1]['span'] if len(ok) else 'NONE'
    prob_by_chat[cid] = g

m, f1s, _ = macro_f1_from_answers(ans, val_raw)
print(f'macro={m:.4f} ' + ' '.join(f'{k}={v:.3f}' for k, v in f1s.items()))

val_raw['pred'] = val_raw.chat_id.map(ans).fillna('NONE')
er = val_raw[val_raw.pred != val_raw.target]

fp = er[(er.target == 'NONE') & (er.pred != 'NONE')]
fn = er[(er.target != 'NONE') & (er.pred == 'NONE')]
ws = er[(er.target != 'NONE') & (er.pred != 'NONE')]
print(f'\nFP (мы дали цену, золото NONE): {len(fp)} | {fp.vertical.value_counts().to_dict()}')
print(f'FN (золото есть, мы NONE): {len(fn)} | {fn.vertical.value_counts().to_dict()}')
print(f'WRONG SPAN: {len(ws)} | {ws.vertical.value_counts().to_dict()}')

# FN: сколько из-за отсутствия кандидата
missing_cand = 0
for _, r in fn.iterrows():
    has = False
    for mm in json.loads(r.payload):
        if not mm['side'] and r.target in [c['span'] for c in find_candidates(mm['text'])]:
            has = True
    if not has:
        missing_cand += 1
print(f'\nиз FN кандидат не извлечён: {missing_cand}')

random.seed(7)
print('\n===== FN: СЛУЧАЙНЫЕ 25 =====')
for _, r in random.sample(list(fn.iterrows()), 25):
    print('-'*75)
    print(f'ЗОЛОТО: {r.target!r} | {r.vertical}')
    for mm in json.loads(r.payload):
        who = 'BUY ' if not mm['side'] else 'SELL'
        t = mm['text']
        if len(t) < 180:
            print(f'  {who}: {t[:180]}'.replace('\n', '␤'))

print('\n===== WRONG SPAN: ВСЕ 59 =====')
for _, r in ws.iterrows():
    print('-'*75)
    print(f'ЗОЛОТО: {r.target!r} НАШ: {r.pred!r} | {r.vertical}')
