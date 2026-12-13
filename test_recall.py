import pandas as pd, json, sys, random
from collections import Counter
sys.stdout.reconfigure(encoding='utf-8')
from pricelib import find_candidates

df = pd.read_csv('data/train.csv', dtype={'chat_id': str})

hit_text = hit_val = 0
gold_with_price = df[df.target != 'NONE']
misses = []
multi_stats = Counter()
for _, row in gold_with_price.iterrows():
    msgs = json.loads(row.payload)
    cands = []
    for mi, m in enumerate(msgs):
        if m['side']:
            continue
        for c in find_candidates(m['text']):
            c = dict(c)
            c['mi'] = mi
            cands.append(c)
    texts = [c['span'] for c in cands]
    if row.target in texts:
        hit_text += 1
    else:
        misses.append((row, cands))
    multi_stats[len(cands)] += 1

print(f'text hit: {hit_text}/{len(gold_with_price)} = {hit_text/len(gold_with_price):.3f}')
print('candidates per dialog distribution:', dict(sorted(multi_stats.items())))

random.seed(0)
print('\n--- 30 missed examples ---')
for row, cands in random.sample(misses, 30):
    print('='*80)
    print('target:', repr(row.target))
    print('cands :', [(c['span'], c['value']) for c in cands][:12])
    for mi, m in enumerate(json.loads(row.payload)):
        if not m['side']:
            t = m['text']
            if len(t) < 220:
                print(f'  BUY : {t[:220]}'.replace('\n', '␤'))
