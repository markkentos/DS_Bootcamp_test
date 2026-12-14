# -*- coding: utf-8 -*-
"""Обучение классификатора кандидатов + оценка метрики на val."""
import sys
import math
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.stdout.reconfigure(encoding='utf-8')

DROP = ['chat_id', 'vertical', 'span', 'target', 'gold_value', 'mi', 'start', 'end']
TEXT_ENC = ['f_prev_w', 'f_next_w']


def fit_text_enc(train_df, col, alpha=6, beta=60):
    g = train_df.assign(y=(train_df.span == train_df.target).astype(float)) \
        .groupby(col)['y'].agg(['sum', 'count'])
    return ((g['sum'] + alpha) / (g['count'] + beta)).to_dict()


def apply_text_enc(df, enc_map):
    return df[TEXT_ENC].apply(lambda c: c.map(enc_map[c.name]).astype(float))


def make_X(df, encs):
    X = df.drop(columns=DROP).copy()
    for col in TEXT_ENC:
        X[col + '_enc'] = df[col].map(encs[col]).astype(float)
        X[col] = X[col].map(lambda w: len(w))
    return X


def macro_f1_from_answers(pred: dict, gold_df: pd.DataFrame):
    """pred: chat_id -> span. Возвращает (macro_f1, {vertical: f1}, подробности)."""
    from collections import Counter
    stats = {v: Counter() for v in ['Goods', 'Transport', 'Realty', 'Services']}
    for _, row in gold_df.iterrows():
        p = pred.get(row.chat_id, 'NONE')
        t = row.target
        st = stats[row.vertical]
        if p != 'NONE':
            st['P'] += 1
        if t != 'NONE':
            st['T'] += 1
        if p != 'NONE' and t != 'NONE' and p == t:
            st['C'] += 1
    f1s = {}
    for v, st in stats.items():
        f1s[v] = 2 * st['C'] / (st['P'] + st['T']) if (st['P'] + st['T']) else 0.0
    macro = sum(f1s.values()) / 4
    return macro, f1s, stats


def predict_dialogs(feats_df, probs, thr):
    """Из кандидатов и вероятностей — ответ на диалог."""
    feats_df = feats_df.assign(prob=probs)
    answers = {}
    for cid, g in feats_df.groupby('chat_id', sort=False):
        i = g['prob'].idxmax()
        answers[cid] = g.loc[i, 'span'] if g.loc[i, 'prob'] >= thr else 'NONE'
    return answers


def main():
    train = pd.read_pickle('candidates_train.pkl')
    val = pd.read_pickle('candidates_val.pkl')
    val_raw = pd.read_csv('data/val.csv', dtype={'chat_id': str})

    # диалоги, где золото не нашлось среди кандидатов — не учим на них (ложные негативы)
    pos_dialogs = set(train.loc[train.span == train.target, 'chat_id'])
    none_dialogs = set(train.loc[train.target == 'NONE', 'chat_id'])
    keep = train.chat_id.isin(pos_dialogs | none_dialogs)
    print('train rows before/after filter:', len(train), int(keep.sum()))
    train = train[keep].reset_index(drop=True)

    encs = {c: fit_text_enc(train, c) for c in TEXT_ENC}

    Xtr = make_X(train, encs)
    Xva = make_X(val, encs)
    # варианты лейблов: точный текст или совпадение значения (семантика «настоящего предложения»)
    ytr_text = (train.span == train.target).astype(int)
    ytr_val = ((train['value'] == train['gold_value']).astype(int) | ytr_text).astype(int)
    yva_text = (val.span == val.target).astype(int)

    model = lgb.LGBMClassifier(
        n_estimators=1500, learning_rate=0.04, num_leaves=63,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
        min_child_samples=40, reg_alpha=0.5, reg_lambda=1.0,
        scale_pos_weight=2.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    model.fit(Xtr, ytr_text, eval_set=[(Xva, yva_text)], eval_metric='binary_logloss',
              callbacks=[lgb.early_stopping(100, verbose=False)])
    print('best iter:', model.best_iteration_)

    probs_va = model.predict_proba(Xva)[:, 1]
    val2 = val.copy()
    val2['prob'] = probs_va

    def answers_argmax_prob(g, thr):
        i = g['prob'].idxmax()
        return g.loc[i, 'span'] if g.loc[i, 'prob'] >= thr else 'NONE'

    def answers_max_value(g, thr):
        ok = g[g['prob'] >= thr]
        if len(ok) == 0:
            return 'NONE'
        return ok.sort_values('value').iloc[-1]['span']

    for strat_name, strat in [('argmax_prob', answers_argmax_prob),
                              ('max_value_pass', answers_max_value)]:
        best = (None, -1, None)
        for thr in np.arange(0.05, 0.95, 0.01):
            ans = {cid: strat(g, thr) for cid, g in val2.groupby('chat_id', sort=False)}
            m, f1s, _ = macro_f1_from_answers(ans, val_raw)
            if m > best[1]:
                best = (thr, m, f1s)
        thr, m, f1s = best
        print(f'{strat_name}: best thr={thr:.2f} macro={m:.4f} '
              + ' '.join(f'{k}={v:.3f}' for k, v in f1s.items()))

    # --- baseline 1: всегда max-value ---
    ans = {}
    for cid, g in val2.groupby('chat_id', sort=False):
        ans[cid] = g.sort_values('value').iloc[-1]['span']
    m, f1s, _ = macro_f1_from_answers(ans, val_raw)
    print(f'baseline max-value: macro={m:.4f} ' + ' '.join(f'{k}={v:.3f}' for k, v in f1s.items()))

    import pickle
    pickle.dump({'model': model, 'encs': encs, 'thr': 0.48}, open('model.pkl', 'wb'))

    imp = sorted(zip(Xtr.columns, model.feature_importances_), key=lambda x: -x[1])
    print('\ntop features:')
    for name, v in imp[:25]:
        print(f'  {v:6d}  {name}')


if __name__ == '__main__':
    main()
