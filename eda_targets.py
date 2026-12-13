import pandas as pd, json, re, sys
from collections import Counter
sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_csv('data/train.csv', dtype={'chat_id': str})
tg = df['target']
print('NONE:', (tg=='NONE').sum(), 'price:', (tg!='NONE').sum())

prices = tg[tg!='NONE']
print('\n--- length distribution ---')
print(prices.str.len().describe())

print('\n--- most common targets ---')
for v, c in Counter(prices).most_common(50):
    print(f'{c:5d}  {v!r}')

print('\n--- targets containing letters ---')
letter = prices[prices.str.contains(r'[а-яА-Яa-zA-Z]', regex=True)]
print(len(letter), 'of', len(prices))
for v, c in Counter(letter).most_common(60):
    print(f'{c:5d}  {v!r}')
