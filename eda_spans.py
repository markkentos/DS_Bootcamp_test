import pandas as pd, json, re, sys
from collections import Counter
sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_csv('data/train.csv', dtype={'chat_id': str})

def find_span(row):
    """Find target text in buyer messages, return (msg_idx, pos, ctx_before, target, ctx_after)."""
    t = row.target
    msgs = json.loads(row.payload)
    for mi, m in enumerate(msgs):
        if m['side']:  # seller
            continue
        start = 0
        while True:
            p = m['text'].find(t, start)
            if p < 0:
                break
            # check it's not part of a longer number/word
            pre = m['text'][p-1:p]
            post = m['text'][p+len(t):p+len(t)+1]
            ok_pre = not (pre.isdigit() or pre.isalpha() or pre in '.')
            ok_post = not (post.isdigit() or post.isalpha())
            if ok_pre and ok_post:
                a = max(0, p-40); b = min(len(m['text']), p+len(t)+40)
                return mi, p, m['text'][a:p], t, m['text'][p+len(t):b]
            start = p + 1
    return None

found, notfound = 0, 0
samples = []
for _, row in df[df.target != 'NONE'].iterrows():
    r = find_span(row)
    if r:
        found += 1
        samples.append((row.target, r))
    else:
        notfound += 1

print(f'found: {found}, not found: {notfound}')

# Show what comes right after the span (to learn boundary conventions)
after_counter = Counter()
for t, (mi, p, pre, tgt, post) in samples:
    after_counter[post[:3]] += 1
print('\nFirst chars after span:', after_counter.most_common(30))

before_counter = Counter()
for t, (mi, p, pre, tgt, post) in samples:
    before_counter[pre[-3:]] += 1
print('\nLast chars before span:', before_counter.most_common(30))

print('\n--- 60 random samples with context ---')
import random
random.seed(42)
for t, (mi, p, pre, tgt, post) in random.sample(samples, 60):
    ctx = (pre[-35:] + '[' + tgt + ']' + post[:35]).replace('\n', '␤')
    print(f'{tgt!r:20s} | {ctx}')
