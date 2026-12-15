# -*- coding: utf-8 -*-
"""Ансамбль: LightGBM + BIO-таггер на val, подбор стратегии."""
import sys
import pickle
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

model = lgb.LGBMClassifier(
    n_estimators=1200, learning_rate=0.04, num_leaves=63,
    colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
    min_child_samples=40, reg_alpha=0.5, reg_lambda=1.0,
    scale_pos_weight=2.0, random_state=42, n_jobs=-1, verbose=-1)
model.fit(Xtr, ytr, eval_set=[(Xva, (val.span == val.target).astype(int))],
          eval_metric='binary_logloss', callbacks=[lgb.early_stopping(80, verbose=False)])

lg_prob = model.predict_proba(Xva)[:, 1]
v = val.copy()
v['lgprob'] = lg_prob

# приклейка bert-вероятностей
bv = bert_val[['chat_id', 'mi', 'start', 'end', 'span', 'bprob']]
v = v.merge(bv, on=['chat_id', 'mi', 'start', 'end', 'span'], how='left')
v['bprob'] = v['bprob'].fillna(0.5)
v['score'] = 0.5 * v['lgprob'] + 0.5 * v['bprob']

gold = val_raw.set_index('chat_id')['target'].to_dict()
vert = val_raw.set_index('chat_id')['vertical'].to_dict()


# --- простая универсальная функция оценки по колонке score ---
def evaluate(df, col, thrs=np.arange(0.05, 0.96, 0.025), max_value=True):
    groups = list(df.groupby('chat_id', sort=False))
    prepared = []
    for cid, g in groups:
        prepared.append((cid, g['value'].to_numpy(), g[col].to_numpy(),
                         g['span'].tolist()))
    best = (None, -1, None)
    for thr in thrs:
        ans = {}
        for cid, values, probs, spans in prepared:
            ok = probs >= thr
            if not ok.any():
                ans[cid] = 'NONE'
            elif max_value:
                ans[cid] = spans[int(np.argmax(np.where(ok, values, -1)))]
            else:
                ans[cid] = spans[int(np.argmax(probs))]
        m, f1s, _ = macro_f1_from_answers(ans, val_raw)
        if m > best[1]:
            best = (thr, m, f1s)
    thr, m, f1s = best
    print(f'{col} max_value={max_value}: thr={thr:.2f} macro={m:.4f} '
          + ' '.join(f'{k}={v:.3f}' for k, v in f1s.items()))
    return thr, m


if __name__ == '__main__':
    evaluate(v, 'lgprob')
    evaluate(v, 'bprob')
    evaluate(v, 'score')
    for w in [0.3, 0.7]:
        v['score_w'] = w * v['lgprob'] + (1 - w) * v['bprob']
        evaluate(v, 'score_w')
    evaluate(v, 'bprob', max_value=False)
    evaluate(v, 'score', max_value=False)
