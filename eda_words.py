import pandas as pd, json, re, sys
from collections import Counter
sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_csv('data/train.csv', dtype={'chat_id': str})
prices = df.target[df.target != 'NONE']

WORD = r'(?:[а-яА-ЯёЁ]+[ \u00a0]?)+'
word_targets = prices[prices.str.fullmatch(WORD)]
print('pure-word targets:', len(word_targets))
for v, c in Counter(word_targets).most_common(80):
    print(f'{c:4d}  {v!r}')

print()
print('--- mixed word+digit targets ---')
mixed = prices[prices.str.contains(r'[а-яА-ЯёЁ]', regex=True) & prices.str.contains(r'\d', regex=True)]
for v, c in Counter(mixed).most_common(50):
    print(f'{c:4d}  {v!r}')
