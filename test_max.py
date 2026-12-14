import pandas as pd, json, sys
from collections import Counter
sys.stdout.reconfigure(encoding='utf-8')
from pricelib import find_candidates

def dialog_candidates(payload):
    msgs = json.loads(payload)
    out = []
    for mi, m in enumerate(msgs):
        if m['side']:
            continue
        for c in find_candidates(m['text']):
            c = dict(c)
            c['mi'] = mi
            out.append(c)
    return out

for name in ['train', 'val']:
    df = pd.read_csv(f'data/{name}.csv', dtype={'chat_id': str})
    gold_rows = df[df.target != 'NONE']
    stat = Counter()
    none_cands = Counter()
    for _, row in df.iterrows():
        cands = dialog_candidates(row.payload)
        if row.target == 'NONE':
            none_cands[len(cands)] += 1
            continue
        if not cands:
            stat['no_cands'] += 1
            continue
        mx = max(c['value'] for c in cands)
        stat['has_cands'] += 1
        if row.target in [c['span'] for c in cands]:
            gc = [c for c in cands if c['span'] == row.target][0]
            if abs(gc['value'] - mx) < 1e-6:
                stat['gold_is_max'] += 1
            else:
                stat['gold_not_max'] += 1
        else:
            stat['gold_missing'] += 1
    print(name, dict(stat))
    tot_none = sum(none_cands.values())
    z = sum(v for k, v in none_cands.items() if k == 0)
    print(f'  NONE dialogs: {tot_none}, без кандидатов: {z} ({z/tot_none:.1%})')
