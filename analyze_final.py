# -*- coding: utf-8 -*-
"""Ошибки ансамбля на val при финальной конфигурации."""
import sys, json, random
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.stdout.reconfigure(encoding='utf-8')
from train_model import fit_text_enc, make_X, macro_f1_from_answers, TEXT_ENC
from make_answer import V_THR, WEIGHTS

train = pd.read_pickle('candidates_train.pkl')
val = pd.read_pickle('candidates_val.pkl')
val_raw = pd.read_csv('data/val.csv', dtype={'chat_id': str})
bert_val = pd.read_pickle('bert_probs_val.pkl')

encs = {c: fit_text_enc(train, c) for c in TEXT_ENC}
Xtr = make_X(train, encs)
Xva = make_X(val, encs)
model = lgb.LGBMClassifier(
    n_estimators=1200, learning_rate=0.04, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
    min_child_samples=40, reg_alpha=0.5, reg_lambda=1.0,
    scale_pos_weight=2.0, random_state=42, n_jobs=1, verbose=-1)
model.fit(Xtr, (train.span == train.target).astype(int))

v = val.copy()
v['lg'] = model.predict_proba(Xva)[:, 1]
bv = bert_val[['chat_id', 'mi', 'start', 'end', 'span', 'bprob']]
v = v.merge(bv, on=['chat_id', 'mi', 'start', 'end', 'span'], how='left')
v['bprob'] = v['bprob'].fillna(0.5)
v['score'] = WEIGHTS['lg'] * v['lg'] + WEIGHTS['bert'] * v['bprob']

ans = {}
score_info = {}
for cid, g in v.groupby('chat_id', sort=False):
    vert = g['vertical'].iloc[0]
    thr = V_THR.get(vert, 0.52)
    i = g['score'].idxmax()
    ans[cid] = g.loc[i, 'span'] if g.loc[i, 'score'] >= thr else 'NONE'
    score_info[cid] = (g.loc[i, 'lg'], g.loc[i, 'bprob'])

m, f1s, stats = macro_f1_from_answers(ans, val_raw)
print(f'macro={m:.4f} ' + ' '.join(f'{k}={x:.3f}' for k, x in f1s.items()))
for x, st in stats.items():
    print(f'  {x}: P={st["P"]} T={st["T"]} C={st["C"]}')

val_raw['pred'] = val_raw.chat_id.map(ans).fillna('NONE')
er = val_raw[val_raw.pred != val_raw.target]
fp = er[(er.target == 'NONE') & (er.pred != 'NONE')]
fn = er[(er.target != 'NONE') & (er.pred == 'NONE')]
ws = er[(er.target != 'NONE') & (er.pred != 'NONE')]
print(f'\nFP: {len(fp)} | FN: {len(fn)} | WRONG: {len(ws)}')

random.seed(11)
print('\n===== FN 15 =====')
for _, r in random.sample(list(fn.iterrows()), 15):
    print('-'*70)
    print(f'ЗОЛОТО: {r.target!r} | {r.vertical} | топ-score: {score_info.get(r.chat_id)}')
    for mm in json.loads(r.payload):
        if not mm['side'] and len(mm['text']) < 160:
            print('  BUY:', mm['text'][:160].replace('\n', '␤'))

print('\n===== WRONG 12 =====')
for _, r in random.sample(list(ws.iterrows()), 12):
    print('-'*70)
    print(f'ЗОЛОТО: {r.target!r} НАШИ: {r.pred!r} | {r.vertical}')
    for mm in json.loads(r.payload):
        if not mm['side'] and len(mm['text']) < 160:
            print('  BUY:', mm['text'][:160].replace('\n', '␤'))
