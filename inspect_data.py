import pandas as pd, json, sys
sys.stdout.reconfigure(encoding='utf-8')

for name in ['train', 'val', 'test']:
    df = pd.read_csv(f'data/{name}.csv', dtype={'chat_id': str})
    print(name, df.shape, df.columns.tolist())
    print(df['vertical'].value_counts().to_dict())
    if 'target' in df.columns:
        print('target NONE share:', (df['target'] == 'NONE').mean().round(3))
    print()

# sample rows
df = pd.read_csv('data/train.csv', dtype={'chat_id': str})
for i in range(3):
    row = df.iloc[i]
    print('='*80)
    print('chat_id:', row.chat_id, '| vertical:', row.vertical, '| target:', row.target)
    for m in json.loads(row.payload):
        who = 'SELLER' if m['side'] else 'BUYER '
        print(f"  {who}: {m['text'][:200]}")
