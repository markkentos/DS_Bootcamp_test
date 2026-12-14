import sys, pickle, random
import pandas as pd, numpy as np
sys.stdout.reconfigure(encoding='utf-8')
from train_model import fit_text_enc, make_X, macro_f1_from_answers, TEXT_ENC, DROP

train = pd.read_pickle('candidates_train.pkl')
val = pd.read_pickle('candidates_val.pkl')
val_raw = pd.read_csv('data/val.csv', dtype={'chat_id': str})

encs = {c: fit_text_enc(train, c) for c in TEXT_ENC}
Xva = make_X(val, encs)
bundle = pickle.load(open('model.pkl', 'rb'))
model = bundle['model']
val2 = val.copy()
val2['prob'] = model.predict_proba(Xva)[:, 1]

thr = bundle['thr']
ans = {}
for cid, g in val2.groupby('chat_id', sort=False):
    i = g['prob'].idxmax()
    ans[cid] = g.loc[i, 'span'] if g.loc[i, 'prob'] >= thr else 'NONE'

val_raw['pred'] = val_raw.chat_id.map(ans)
er = val_raw[(val_raw.pred != val_raw.target)]

cat = {
    'gold_price_we_none': er[(er.target != 'NONE') & (er.pred == 'NONE')],
    'we_price_gold_none': er[(er.target == 'NONE') & (er.pred != 'NONE')],
    'wrong_span_same_val': er[(er.target != 'NONE') & (er.pred != 'NONE')],
}
for k, d in cat.items():
    print(f"{k}: {len(d)}  | {d.vertical.value_counts().to_dict()}")

wr = cat['wrong_span_same_val']
same_val = 0
val_map = dict(zip(val.chat_id, val.span))
valval = val.assign(span=val.span)
val_lookup = val.set_index(['chat_id', 'span'])['value'].to_dict()
for _, r in wr.iterrows():
    a = val_lookup.get((r.chat_id, r.target))
    b = val_lookup.get((r.chat_id, r.pred))
    if a is not None and b is not None and abs(a - b) < 1e-9:
        same_val += 1
print(f'\nwrong span но то же значение: {same_val} из {len(wr)}')

random.seed(5)
print('\n===== GOLD PRICE, МЫ NONE (30) =====')
for _, r in random.sample(list(cat['gold_price_we_none'].iterrows()), 30):
    print('-'*70)
    print('target:', repr(r.target), '| vertical:', r.vertical, '| наш ответ:', r.pred)
    import json
    for m in json.loads(r.payload):
        if not m['side'] and len(m['text']) < 200:
            print('  BUY:', m['text'][:200].replace('\n', '␤'))

print('\n===== МЫ PRICE, GOLD NONE (25) =====')
for _, r in random.sample(list(cat['we_price_gold_none'].iterrows()), 25):
    print('-'*70)
    print('наш ответ:', repr(r.pred), '| vertical:', r.vertical)
    import json
    for m in json.loads(r.payload):
        if not m['side'] and len(m['text']) < 200:
            print('  BUY:', m['text'][:200].replace('\n', '␤'))
