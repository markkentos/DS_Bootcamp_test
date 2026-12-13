import pandas as pd, json, re, sys, random
sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_csv('data/train.csv', dtype={'chat_id': str})

def find_span(row):
    t = row.target
    msgs = json.loads(row.payload)
    for mi, m in enumerate(msgs):
        if m['side']:
            continue
        start = 0
        while True:
            p = m['text'].find(t, start)
            if p < 0:
                break
            pre = m['text'][p-1:p]
            post = m['text'][p+len(t):p+len(t)+1]
            ok_pre = not (pre.isdigit() or pre.isalpha() or pre == '.')
            ok_post = not (post.isdigit() or post.isalpha())
            if ok_pre and ok_post:
                return mi, p
            start = p + 1
    return None

nf = []
for _, row in df[df.target != 'NONE'].iterrows():
    if find_span(row) is None:
        nf.append(row)

print('not found:', len(nf))
random.seed(1)
for row in random.sample(nf, 25):
    print('='*90)
    print('target:', repr(row.target), '| vertical:', row.vertical)
    for m in json.loads(row.payload):
        if not m['side']:
            print('  BUY :', m['text'][:250].replace('\n', '␤'))
