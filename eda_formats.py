import pandas as pd, json, re, sys
from collections import Counter
sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_csv('data/train.csv', dtype={'chat_id': str})
prices = df.target[df.target != 'NONE']

pat = re.compile(r'[-—–/]')
dash = prices[prices.str.contains(pat)]
print('targets with dash/slash:', len(dash))
for v, c in Counter(dash).most_common(40):
    print(f'{c:4d}  {v!r}')

print('\n--- targets ending with currency ---')
cur = prices[prices.str.contains(r'р$|₽$|руб|Rub|USD|\\$|евро', regex=True)]
print(len(cur), 'total; common:')
for v, c in Counter(cur).most_common(30):
    print(f'{c:4d}  {v!r}')

print('\n--- targets with space inside ---')
sp = prices[prices.str.contains(' ')]
print(len(sp), 'total')
for v, c in Counter(sp).most_common(30):
    print(f'{c:4d}  {v!r}')
