# -*- coding: utf-8 -*-
"""Извлечение кандидатов-цен из текста сообщений."""
import re
import math

NBSP = '\u00a0'

# ---------------------------------------------------------------------------
# Числа (цифровые)
# ---------------------------------------------------------------------------
NUM_GRP_SP = r'\d{1,4}(?:[ \u00a0]\d{3})+'          # 1 000 000 / 13 000 / 5300 000
NUM_GRP_DOT = r'\d{1,3}(?:\.\d{3})+'                # 1.100.000 / 30.000
NUM_GRP_COMMA = r'\d{1,3}(?:,\d{3})+'               # 5,500,000
NUM_GRP_APO = r"\d{1,3}(?:['\u2019\u2032\u00b4]\d{3})+"  # 1'850
NUM_DEC = r'\d+[.,]\d+'                             # 12,5 / 1.1
NUM_INT = r'\d+'                                    # 500
NUMPART = rf'(?:{NUM_GRP_SP}|{NUM_GRP_DOT}|{NUM_GRP_COMMA}|{NUM_GRP_APO}|{NUM_DEC}|{NUM_INT})'

SCALE_K = r'[кkКK]{1,2}(?![а-яёА-ЯЁ])'
SCALE_TR = r'т\.?\s?руб\w*|т\.?\s?[рР](?:\.)?'
SCALE_T = r'[тТ](?![а-яёА-ЯЁ])'
SCALE_TYS = r'тыс\w*(?:\s?\.?\s?(?:руб\w*|[рР](?![а-яёА-ЯЁ])))?'
SCALE_TYSH = r'тыщ\w*|тсч|тыч\w*'
SCALE_MLN = (r'млн|миллион\w*|милион\w*|мильон\w*|млион\w*|мил(?![а-яёА-ЯЁ])|лям\w*|лимон\w*'
             r'|(?<![а-яёА-ЯЁ])м(?![а-яёА-ЯЁ\d])|мр(?![а-яёА-ЯЁ])|(?<![а-яёА-ЯЁ])мл(?![а-яёА-ЯЁ])')
SCALE_ANY = rf'(?:{SCALE_TYS}|{SCALE_TYSH}|{SCALE_TR}|{SCALE_MLN}|{SCALE_K}|{SCALE_T})'

CUR = r'(?:₽|\$|руб\w*|[рР](?![а-яёА-ЯЁ])|rub|евро|еубл|уе|y\.?e|@)'
RATE = r'/\s?(?:мес\w*|месяц\w*|час\w*|м2|кв\.*\s?м|сут\w*|день|недел\w*|шт\w*|м\.?п\.)'
RATE2 = r'[ ](?:в|на)[ ](?:месяц\w*|мес\b|день|сутк\w*|час\w*|недел\w*|год)'

RANGE = r'\s?[-–—]\s?'

SP1 = r'[ \u00a0]?'
DOT1 = r'[ \u00a0.]?'
SUF = (
    rf'(?P<suf>'
    rf'(?:{DOT1}(?:{SCALE_ANY}))?'    # масштаб
    rf'(?:{DOT1}{CUR})?'              # валюта
    rf'(?:{RATE}|{RATE2})?'           # /мес, в месяц ...
    rf')'
)
# составная сумма после масштаба: «1млн 150», «1лям 200тр»
COMPOUND = (
    rf'(?P<comp>{SP1}(?:{NUMPART})(?:{SP1}(?:{SCALE_ANY}))?(?:{SP1}{CUR})?)?'
)

NUM_RE = re.compile(
    rf'(?P<num>{NUMPART})(?:{RANGE}(?P<up>{NUMPART}))?{SUF}{COMPOUND}',
    re.VERBOSE,
)

# ---------------------------------------------------------------------------
# Прописные числа
# ---------------------------------------------------------------------------
WORD_VAL = {
    'ноль': 0, 'один': 1, 'одна': 1, 'одно': 1, 'одну': 1, 'одиннадцать': 11,
    'единицу': 1, 'единичку': 1, 'единичка': 1,
    'два': 2, 'две': 2, 'двенадцать': 12, 'тринадцать': 13, 'четырнадцать': 14,
    'пятнадцать': 15, 'шестнадцать': 16, 'семнадцать': 17, 'восемнадцать': 18,
    'девятнадцать': 19, 'три': 3, 'четыре': 4, 'пять': 5, 'шесть': 6,
    'семь': 7, 'восемь': 8, 'девять': 9, 'десять': 10,
    'двадцать': 20, 'тридцать': 30, 'сорок': 40, 'пятьдесят': 50,
    'шестьдесят': 60, 'семьдесят': 70, 'восемьдесят': 80, 'девяносто': 90,
    'сто': 100, 'сотню': 100, 'сотку': 100, 'сотка': 100, 'сотен': 100,
    'двести': 200, 'триста': 300, 'трёхсот': 300, 'четыреста': 400,
    'пятьсот': 500, 'шестьсот': 600, 'семьсот': 700, 'восемьсот': 800,
    'девятьсот': 900,
    'полтинник': 50, 'полтос': 50, 'полтоса': 50, 'пятак': 5, 'пятачок': 5,
    'пятёрку': 5, 'пятёрка': 5, 'десятку': 10, 'десять': 10, 'двадцатку': 20,
    'пятидесятку': 50, 'полтинника': 50,
    'полтора': 1.5, 'полторы': 1.5,
}
SCALE_WORD_VAL = {
    'тысяча': 1000, 'тысячу': 1000, 'тысячи': 1000, 'тысяч': 1000,
    'тыщу': 1000, 'тыщи': 1000, 'тыщ': 1000, 'тысячах': 1000,
    'штуку': 1000, 'штуки': 1000, 'штук': 1000,
    'миллион': 1e6, 'миллиона': 1e6, 'миллионов': 1e6, 'миллиону': 1e6,
    'миллионе': 1e6, 'милион': 1e6, 'мильон': 1e6, 'лям': 1e6, 'ляма': 1e6,
    'ляму': 1e6, 'лямов': 1e6, 'ляме': 1e6, 'лимон': 1e6, 'лимонов': 1e6,
    'полмиллиона': 5e5, 'полуляма': 5e5, 'пол ляма': 5e5,
}
_W = sorted(set(WORD_VAL) | set(SCALE_WORD_VAL), key=len, reverse=True)
_W += ['рублей', 'рубля', 'руб', 'р', 'тыщ', 'без']
WORD_RE = re.compile(
    r'(?<![а-яё])((?:' + '|'.join(map(re.escape, _W)) + r')(?:[ ](?:'
    + '|'.join(map(re.escape, _W)) + r'))+?)(?![а-яё])',
    re.IGNORECASE,
)
_WORD_NUM = '|'.join(map(re.escape, sorted(WORD_VAL, key=len, reverse=True)))
_WORD_SCALE = '|'.join(map(re.escape, sorted(SCALE_WORD_VAL, key=len, reverse=True)))
WORD_SINGLE_RE = re.compile(
    r'(?<![а-яё])((?:' + _WORD_SCALE + r')|(?:(?:' + _WORD_NUM + r')(?:[ ](?:'
    + _WORD_SCALE + r'))?))(?![а-яё])',
    re.IGNORECASE,
)

# масштабное слово + число: «лям 150», «Миллион 700»
WORDSCALE_NUM_RE = re.compile(
    rf'(?<![а-яё\d])(?P<w>{_WORD_SCALE})[ \u00a0.]*?(?P<n>{NUMPART})(?![а-яё\d])',
    re.IGNORECASE,
)

# прописное число + цифры: «два пятьсот» = 2500
WORDWORD_NUM_RE = re.compile(
    rf'(?<![а-яё])(?P<w>{_WORD_NUM})[ \u00a0]+(?P<n>\d{{1,3}})(?![\d%])(?![а-яё])',
    re.IGNORECASE,
)

PLACEHOLDER_RE = re.compile(r'<[A-Z]+-?#?\d*>')

DATELIKE_RE = re.compile(r'0\d[.,]\d{1,2}(?:[.,]\d{2,4})?$')
YEAR_NEAR_RE = re.compile(r'год|\bг\b|г\.', re.IGNORECASE)


def _has_mln_scale(sp: str):
    return bool(re.search(
        r'млн|миллион|милион|мильон|млион|лям|лимон|(?<![а-яёА-ЯЁ\d])м(?![а-яёА-ЯЁ\d])|(?<![а-яёА-ЯЁ\d])мл(?![а-яёА-ЯЁ])|мр(?![а-яёА-ЯЁ])',
        sp, re.IGNORECASE))


def _has_scale(sp: str):
    return bool(re.search(r'тыс|тыщ|тыч|тсч|тр|(?<![а-яёА-ЯЁ])т(?![а-яёА-ЯЁ])|[кkКK]{1,2}(?![а-яёА-ЯЁ])|'
                          r'млн|миллион|милион|мильон|млион|лям|лимон|(?<![а-яёА-ЯЁ\d])м(?![а-яёА-ЯЁ\d])|'
                          r'(?<![а-яёА-ЯЁ\d])мл(?![а-яёА-ЯЁ])|мр(?![а-яёА-ЯЁ])', sp, re.IGNORECASE))


def _is_year(span, text, end):
    """Похоже на год (1990-2039 рядом со словом «год»)."""
    m = re.fullmatch(r'(19[89]\d|20[0-3]\d)', span)
    if m and YEAR_NEAR_RE.search(text[end:end + 12]):
        return True
    if m and re.search(r'(19[89]\d|20[0-3]\d)[ ]?г', span):
        return True
    return False


def _num_token_value(tok: str):
    """Значение цифрового токена (без масштаба)."""
    t = tok.replace(NBSP, '').replace(' ', '')
    if re.fullmatch(r'\d{1,3}(?:\.\d{3})+', t):
        return float(t.replace('.', ''))
    if re.fullmatch(r'\d{1,3}(?:,\d{3})+', t):
        return float(t.replace(',', ''))
    if re.fullmatch(r"\d{1,3}(?:['\u2019\u2032\u00b4]\d{3})+", t):
        return float(re.sub(r"['\u2019\u2032\u00b4]", '', t))
    if re.fullmatch(r'\d+[.,]\d+', t):
        return float(t.replace(',', '.'))
    return float(t)


def parse_word_seq(seq: str):
    """Значение последовательности прописных слов."""
    toks = seq.lower().replace(NBSP, ' ').split()
    toks = [w.strip('.,') for w in toks]
    # «два пятьсот» -> 2500: число + сотни
    vals = [WORD_VAL.get(w) for w in toks]
    known = [v for v in vals if v is not None]
    if len(known) >= 2 and vals[-1] is not None and 100 <= vals[-1] <= 900 \
            and vals[-2] is not None and vals[-2] < 100:
        rest = SCALE_WORD_VAL.get(toks[-1]) if toks[-1] in SCALE_WORD_VAL else None
        base = vals[-2] * 1000 + vals[-1]
        if len(known) == 2:
            return base
    total = 0.0
    cur = 0.0
    seen_scale = 0.0
    for w in toks:
        if w in SCALE_WORD_VAL:
            v = SCALE_WORD_VAL[w]
            if cur:
                total += cur * v
                cur = 0.0
            else:
                total += v
            seen_scale = max(seen_scale, v)
        elif w in WORD_VAL:
            cur += WORD_VAL[w]
    total += cur
    if seen_scale >= 1e6 and 0 < cur < 1000:
        total += cur * 999  # «миллион пятьдесят» -> 1 050 000
    return total


def _pair_scale(text_between: str):
    """Множитель по суффиксу между числом и следующим числом/концом."""
    if re.search(SCALE_MLN, text_between):
        return 1e6
    if re.search(rf'(?:{SCALE_TYS}|{SCALE_TYSH}|{SCALE_TR}|{SCALE_K}|{SCALE_T})', text_between):
        return 1e3
    return 1.0


def span_value(span: str):
    """Числовое значение извлечённого спана."""
    s = span.replace(NBSP, ' ')
    matches = list(re.finditer(NUMPART, s))
    if not matches:
        return parse_word_seq(s)
    vals = []
    scales = []
    for i, m in enumerate(matches):
        end = m.end()
        mid = s[end:matches[i + 1].start()] if i + 1 < len(matches) else s[end:]
        v = _num_token_value(m.group(0))
        sc = _pair_scale(mid)
        scales.append(sc)
        vals.append(v * sc)
    total = sum(vals)
    # «1млн 150» -> 150 * 1000, если главный масштаб млн
    if len(vals) > 1:
        main_sc = max(scales)
        last_sc = scales[-1]
        if main_sc == 1e6 and last_sc == 1.0 and vals[-1] < 1000:
            total += vals[-1] * 999
    return total


def find_candidates(text: str):
    """Все кандидаты-цены в тексте сообщения.

    Возвращает список dict: start, end, span, value, kind ('digit'|'word').
    """
    text = text or ''
    spans = []

    def ok_guard(s, e):
        nxt = text[e:e + 2]
        prev = text[s - 1:s]
        if nxt.startswith('%'):
            return False
        if re.match(r'[xх]\d', nxt):
            return False
        if prev and prev.lower() in ('x', 'х'):
            return False
        return True

    # цифровые кандидаты: диапазон схлопываем в верхнюю границу
    for m in NUM_RE.finditer(text):
        if PLACEHOLDER_RE.search(m.group(0)):
            continue
        up = m.group('up')
        start = m.start('up') if up is not None else m.start()
        end = m.end()
        comp = m.group('comp')
        # составную сумму («1млн 150») разрешаем только после млн-масштаба
        if comp and not re.search(r'млн|миллион|милион|мильон|млион|лям|лимон|(?<![а-яё])мл(?![а-яё])|м(?![а-яё\d])|мр(?![а-яё])', m.group('suf')):
            end = m.end('suf')
        span = text[start:end]
        if PLACEHOLDER_RE.search(span):
            continue
        if DATELIKE_RE.search(span):
            continue
        if _is_year(span, text, end):
            continue
        if not ok_guard(start, end):
            continue
        val = span_value(span)
        # «300000т.р» — число уже в тысячах, масштаб избыточен
        face_m = re.match(NUMPART, span.replace(NBSP, ' '))
        face = _num_token_value(face_m.group(0)) if face_m else 0
        if face >= 10000 and _has_scale(span) and not _has_mln_scale(span):
            val = face
        has_mln = _has_mln_scale(span)
        spans.append((start, end, span, val))
        # хвостовой вариант («Миллион 700» -> «700»), если в спане >=2 чисел
        if comp or (up is not None):
            nums = list(re.finditer(NUMPART, span))
            if len(nums) >= 2 and not (nums[-1].start() == 0):
                tstart = start + nums[-1].start()
                tspan = text[tstart:end]
                tval = span_value(tspan)
                if has_mln and tval < 1000:
                    tval *= 1e3
                spans.append((tstart, end, tspan, tval))

    # масштабное слово + число («лям 150», «Миллион 700»)
    for m in WORDSCALE_NUM_RE.finditer(text):
        span = m.group(0)
        if PLACEHOLDER_RE.search(span):
            continue
        sc = parse_word_seq(m.group('w'))
        nv = _num_token_value(m.group('n'))
        if sc >= 1e6:
            v = sc + nv * 1e3
        else:
            v = max(sc, nv * 1e3)
        spans.append((m.start(), m.end(), span, v))

    # прописное число + цифры («два пятьсот» = 2500)
    for m in WORDWORD_NUM_RE.finditer(text):
        span = m.group(0)
        if PLACEHOLDER_RE.search(span):
            continue
        wv = WORD_VAL.get(m.group('w').lower(), 0)
        nv = _num_token_value(m.group('n'))
        if wv >= 20:
            v = wv * 1e3 + nv
        else:
            v = wv + nv
        spans.append((m.start(), m.end(), span, v))

    # прописные
    for m in WORD_SINGLE_RE.finditer(text):
        span = m.group(1)
        if PLACEHOLDER_RE.search(span):
            continue
        v = parse_word_seq(span)
        if v and v > 0:
            spans.append((m.start(), m.end(), span, v))

    # составные прописные («девятнадцать тысяч», «один миллион восемьсот руб»)
    for m in WORD_RE.finditer(text):
        span = m.group(1)
        if PLACEHOLDER_RE.search(span):
            continue
        v = parse_word_seq(span)
        if v and v > 1:
            spans.append((m.start(), m.end(), span, v))

    # убираем вложенные (полностью покрытые более длинными) кандидаты
    spans.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    kept = []
    for s0, e0, sp, v in spans:
        inside = any(s0 >= a and e0 <= b for a, b, _, _ in kept)
        if not inside:
            kept.append((s0, e0, sp, v))
    kept.sort()

    # склейка «1.м ..400т» / «2 м 400»: разрыв из точек/пробелов и есть масштаб
    merged_extra = []
    i = 0
    while i < len(kept):
        j = i
        cur = kept[i]
        while j + 1 < len(kept):
            nxt = kept[j + 1]
            gap = text[cur[1]:nxt[0]]
            if re.fullmatch(r'[ .\u00a0]{1,3}', gap or '') and (
                    _has_scale(cur[2]) or _has_scale(nxt[2])):
                nv = nxt[3]
                if _has_mln_scale(cur[2]) and nv < 1000 and not _has_scale(nxt[2]):
                    nv *= 1e3
                cur = (cur[0], nxt[1], text[cur[0]:nxt[1]], cur[3] + nv)
                j += 1
            else:
                break
        if j > i:
            span = cur[2]
            if not PLACEHOLDER_RE.search(span):
                merged_extra.append(cur)
                nums = list(re.finditer(NUMPART, span))
                if len(nums) >= 2 and nums[-1].start() > 0:
                    tstart = cur[0] + nums[-1].start()
                    tspan = text[tstart:cur[1]]
                    tval = span_value(tspan)
                    if _has_mln_scale(span) and tval < 1000:
                        tval *= 1e3
                    merged_extra.append((tstart, cur[1], tspan, tval))
            i = j + 1
        else:
            i += 1

    out = []
    seen = set()
    for s0, e0, sp, v in kept + merged_extra:
        key = (s0, e0, sp)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            'start': s0, 'end': e0, 'span': sp, 'value': v,
            'kind': 'word' if re.search(r'[а-яёА-ЯЁ]', sp) else 'digit',
        })
    out.sort(key=lambda x: x['start'])
    return out
