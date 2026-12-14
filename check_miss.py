import pandas as pd, json, sys
sys.stdout.reconfigure(encoding='utf-8')
from pricelib import find_candidates

df = pd.read_csv('data/train.csv', dtype={'chat_id': str})
misses = []
for _, row in df[df.target != 'NONE'].iterrows():
    texts = []
    for m in json.loads(row.payload):
        if not m['side']:
            texts.extend(c['span'] for c in find_candidates(m['text']))
    if row.target not in texts:
        misses.append(row)
print('misses:', len(misses))
from collections import Counter
print(Counter(m.target for m in misses).most_common(40))
# где встречается таргет 2018 как цена?
yr = df[df.target.isin(['2018', '2019', '2020', '2021', '2017', '2016'])]
print('\nгод-подобные таргеты:', len(yr))
for _, r in yr.head(6).iterrows():
    print('gold:', r.target, '| vertical:', r.vertical)
    for m in json.loads(r.payload):
        if not m['side']:
            print('  BUY:', m['text'][:120].replace('\n', '␤'))
