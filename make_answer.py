# -*- coding: utf-8 -*-
"""Финальный пайплайн: обучение на train(+val), предсказание test, answer.csv."""
import argparse
import sys
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.stdout.reconfigure(encoding='utf-8')
from train_model import fit_text_enc, make_X, macro_f1_from_answers, TEXT_ENC

THR = 0.61          # порог для ансамбля mean(lgbm_avg, bert), подобран на val
WEIGHTS = dict(lg=0.5, bert=0.5)
STRATEGY = 'argmax_prob'   # 'max_value' | 'argmax_prob'
SEEDS = [42, 123, 777]


def load_tables():
    train = pd.read_pickle('candidates_train.pkl')
    val = pd.read_pickle('candidates_val.pkl')
    test = pd.read_pickle('candidates_test.pkl')
    return train, val, test


def main(use_bert=True, train_on_val=True, thr=THR, out='answer.csv'):
    train, val, test = load_tables()
    bert_test = None
    if use_bert:
        bert_test = pd.read_pickle('bert_probs_test.pkl')

    fit_df = pd.concat([train, val] if train_on_val else [train], ignore_index=True)
    # фильтр: диалоги с ненайденным золотом не учим (ложные негативы)
    pos_dialogs = set(fit_df.loc[fit_df.span == fit_df.target, 'chat_id'])
    none_dialogs = set(fit_df.loc[fit_df.target == 'NONE', 'chat_id'])
    keep = fit_df.chat_id.isin(pos_dialogs | none_dialogs)
    fit_df = fit_df[keep].reset_index(drop=True)

    encs = {c: fit_text_enc(train, c) for c in TEXT_ENC}   # энкодинги только по train — честно
    Xfit = make_X(fit_df, encs)
    yfit = (fit_df.span == fit_df.target).astype(int)

    # усреднение по сидам против недетерминизма LGBM
    n_iter = 1600 if train_on_val else 1200
    probs = []
    for seed in SEEDS:
        model = lgb.LGBMClassifier(
            n_estimators=n_iter, learning_rate=0.04, num_leaves=63,
            colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
            min_child_samples=40, reg_alpha=0.5, reg_lambda=1.0,
            scale_pos_weight=2.0, random_state=seed, n_jobs=-1, verbose=-1)
        model.fit(Xfit, yfit)
        probs.append(model.predict_proba(make_X(test, encs), )[:, 1])
    prob = np.mean(probs, axis=0)
    t = test.copy()
    t['score'] = prob

    if use_bert:
        bt = bert_test[['chat_id', 'mi', 'start', 'end', 'span', 'bprob']]
        t = t.merge(bt, on=['chat_id', 'mi', 'start', 'end', 'span'], how='left')
        t['bprob'] = t['bprob'].fillna(0.5)
        t['score'] = WEIGHTS['lg'] * t['score'] + WEIGHTS['bert'] * t['bprob']

    ans = {}
    for cid, g in t.groupby('chat_id', sort=False):
        i = g['score'].idxmax()
        ans[cid] = g.loc[i, 'span'] if g.loc[i, 'score'] >= thr else 'NONE'

    test_raw = pd.read_csv('data/test.csv', dtype={'chat_id': str})
    preds = test_raw.chat_id.map(lambda c: ans.get(c, 'NONE'))
    out_df = pd.DataFrame({'chat_id': test_raw.chat_id, 'target_price': preds})
    # CSV: поля с запятой — в кавычки (pandas сам), кодировка utf-8
    out_df.to_csv(out, index=False, encoding='utf-8')
    print('written', out, '| rows:', len(out_df),
          '| prices:', (preds != 'NONE').sum(), '| NONE:', (preds == 'NONE').sum())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-bert', action='store_true')
    ap.add_argument('--no-val', action='store_true')
    ap.add_argument('--thr', type=float, default=THR)
    ap.add_argument('--out', default='answer.csv')
    args = ap.parse_args()
    main(use_bert=not args.no_bert, train_on_val=not args.no_val, thr=args.thr, out=args.out)
