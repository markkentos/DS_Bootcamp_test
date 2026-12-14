# -*- coding: utf-8 -*-
"""Свип гиперпараметров LightGBM + стратегий выбора (быстрая версия)."""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.stdout.reconfigure(encoding='utf-8')
from train_model import fit_text_enc, make_X, macro_f1_from_answers, TEXT_ENC

train = pd.read_pickle('candidates_train.pkl')
val = pd.read_pickle('candidates_val.pkl')
val_raw = pd.read_csv('data/val.csv', dtype={'chat_id': str})

encs = {c: fit_text_enc(train, c) for c in TEXT_ENC}
Xtr = make_X(train, encs)
ytr = (train.span == train.target).astype(int)
Xva = make_X(val, encs)

# предрасчёт: dialog -> (values[], spans[], probs[])
dialogs = []
for cid, g in val.groupby('chat_id', sort=False):
    dialogs.append((cid, g['value'].to_numpy(), g['span'].tolist()))
gold = val_raw.set_index('chat_id')['target'].to_dict()
vert = val_raw.set_index('chat_id')['vertical'].to_dict()


def answers_for(dialog_probs, thr, strat):
    ans = {}
    for cid, values, spans, probs in dialog_probs:
        ok = probs >= thr
        if not ok.any():
            ans[cid] = 'NONE'
            continue
        if strat == 'argmax_prob':
            ans[cid] = spans[int(np.argmax(probs))]
        elif strat == 'max_value_pass':
            ans[cid] = spans[int(np.argmax(np.where(ok, values, -1)))]
        else:  # high_conf
            hc = probs >= min(thr + 0.15, 0.99)
            src = hc if hc.any() else ok
            ans[cid] = spans[int(np.argmax(np.where(src, values, -1)))]
    return ans


THRS = np.arange(0.10, 0.90, 0.02)


def eval_model(model, tag):
    probs = model.predict_proba(Xva)[:, 1]
    dialog_probs = []
    i = 0
    for cid, values, spans in dialogs:
        n = len(spans)
        dialog_probs.append((cid, values, spans, probs[i:i + n]))
        i += n
    out = {}
    for strat in ['max_value_pass', 'high_conf', 'argmax_prob']:
        best = (None, -1, None)
        for thr in THRS:
            ans = answers_for(dialog_probs, thr, strat)
            m, f1s, _ = macro_f1_from_answers(ans, val_raw)
            if m > best[1]:
                best = (thr, m, f1s)
        thr, m, f1s = best
        print(f'{tag}/{strat}: thr={thr:.2f} macro={m:.4f} '
              + ' '.join(f'{k}={v:.3f}' for k, v in f1s.items()))
        out[strat] = (thr, m)
    return out


configs = [
    dict(num_leaves=63, min_child_samples=40, scale_pos_weight=2.0, lr=0.04, name='base'),
    dict(num_leaves=63, min_child_samples=40, scale_pos_weight=1.5, lr=0.04, name='spw15'),
    dict(num_leaves=127, min_child_samples=25, scale_pos_weight=2.0, lr=0.04, name='deep'),
    dict(num_leaves=63, min_child_samples=40, scale_pos_weight=2.0, lr=0.04, colsample=0.6, name='cols06'),
]
if __name__ == '__main__':
    for cfg in configs:
        m = lgb.LGBMClassifier(
            n_estimators=1200, learning_rate=cfg['lr'], num_leaves=cfg['num_leaves'],
            colsample_bytree=cfg.get('colsample', 0.8), subsample=0.8, subsample_freq=1,
            min_child_samples=cfg['min_child_samples'], reg_alpha=0.5, reg_lambda=1.0,
            scale_pos_weight=cfg['scale_pos_weight'], random_state=42, n_jobs=-1, verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, (val.span == val.target).astype(int))],
              eval_metric='binary_logloss', callbacks=[lgb.early_stopping(80, verbose=False)])
        eval_model(m, cfg['name'])
