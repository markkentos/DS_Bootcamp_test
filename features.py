# -*- coding: utf-8 -*-
"""Построение таблицы кандидатов с признаками для классификатора."""
import json
import re
import math
import pickle
import pandas as pd
from pricelib import find_candidates, _num_token_value

NBSP = '\u00a0'

# --- индикаторы контекста ------------------------------------------------
BEFORE_OFFER = re.compile(
    r'(за|до|максим\w*|макс\w*|бюджет\w*|предлага\w*|предлож\w*|готов\w*|забер\w*|'
    r'куплю|купим|возьм\w*|отда\w*|заплач\w*|плат\w*|наличк\w*|соглас\w*|уступ\w*|'
    r'нравит\w*|рассмотр\w*|договор\w*|меньше|подешевле|дорог\w*|цен\w*|стоит|стоим\w*|'
    r'деньги|денег|придем|приед\w*|сегодня|сразу|покуп\w*|хочу|хотел)', re.IGNORECASE)
AFTER_OFFER = re.compile(
    r'(отда\w*|забер\w*|куплю|куп\w*|прода\w*|продад\w*|договор\w*|подходит|соглас\w*|'
    r'уступ\w*|рассмотр\w*|готов\w*|наличк\w*|сегодня|завтра|бюджет|дорог\w*|цен\w*|'
    r'стоит|покуп\w*|деньги|денег|максим|интерес\w*|актуал\w*|вариант|услов\w*|'
    r'устраива\w*|давайте|давай|тогда|ок)', re.IGNORECASE)
NEGATIVE_CTX = re.compile(
    r'(скидк\w*|скинь\w*|скину|снизь\w*|снизит\w*|уменьш\w*|доставк\w*|пересыл\w*|'
    r'доплат\w*|комисси\w*|залог\w*|обмен\w*|аренд\w*|месяц\w*|мес\b|сут\w*|дня|день|'
    r'недел\w*|год\w*|час\w*|км\b|литр\w*|тонн\w*|кв\.?\s*м|метр\w*|процент\w*|%|'
    r'минус|дешевле на|еще на|ещё на)', re.IGNORECASE)
QUESTION_AFTER = re.compile(
    r'(отда\w*\?|забер\w*\?|куп\w*\?|прода\w*\?|продад\w*\?|подходит\?|договор\w*\?|'
    r'уступ\w*\?|рассмотр\w*\?|\?|^\s*$)', re.IGNORECASE)
QUESTION_WORDS_BEFORE = re.compile(
    r'(сколько|какая|какой|почему|зачем|когда|где|может|можно|стоит ли)', re.IGNORECASE)
INTENT_NEAR = re.compile(
    r'(куплю|купим|возьму|возьмём|заберу|заберём|приед\w*|оплач\w*|перевед\w*|перевес\w*|'
    r'бюджет\w*|максим\w*|последн\w*|крайн\w*|потолок\w*|предел\w*|готов\w*|наличк\w*|'
    r'заинтерес\w*|рассмотр\w*|предлож\w*|предлага\w*|договор\w*|устроит|устраива\w*|'
    r'покуп\w*|торг\w*|цена|ценник|стоим\w*|стоит|дорог|дешев|скидк|уступ)', re.IGNORECASE)
SELLING_CTX = re.compile(
    r'(отдам|отдаю|отдаёт|отдает|продам|продаю|продаёт|продает|продажа|продаём|продаем|'
    r'отдам за|выкуп\w*)', re.IGNORECASE)
PAST_PURCHASE = re.compile(
    r'(покупал\w*|покупаю|брал\w*|обош[её]л|обошлас|обошёлся|обошелся|обходи\w*|платил\w*|'
    r'отдал за|отдала за|заплатил\w*|стОил|стоил|стоила|стояли)', re.IGNORECASE)
OTHER_MARKET = re.compile(
    r'(наш[её]л\w*|нашла|нашли|в другом|у другого|другой продаёт|другой продает|'
    r'на авито|там продают|видел за|видела за|предложили|предлагают|стоят|стоит новый|'
    r'в магазине|в озон|на озон|сdek|сдек|продавал\w*)', re.IGNORECASE)
CREDIT_CTX = re.compile(r'(кредит\w*|одобр\w*|ипотек\w*|рассрочк\w*|мат\.? капитал\w*|выкуп\w*)', re.IGNORECASE)
SIZE_CTX = re.compile(
    r'(размер\w*|объ[её]м\w*|кв\.?\s?(?:м|м\w*)|метр\w*|см\b|дюйм\w*|диагонал\w*|'
    r'тали\w*|рост\w*|вес\w*|литр\w*|мл\b|грамм\w*|кг\b)', re.IGNORECASE)
YEAR_CTX = re.compile(r'(год\w*|г\.|г\b|\d{2}\s*г\b|фифа|фиф[ао])', re.IGNORECASE)
ENGINE_CTX = re.compile(r'(литр\w*|объ[её]м\s*(двигател\w*)?|атмо\w*|турбо|дизел\w*|бензин\w*|'
                        r'двигател\w*|\d[.,]\d\s*л\b)', re.IGNORECASE)

QUESTION_RE = re.compile(r'\?')
PLACEHOLDER_RE = re.compile(r'<[A-Z]+-?#?\d*>')


def norm_word(w):
    return re.sub(r'[^\wа-яё]', '', w.lower())


def _face_value(tok):
    from pricelib import _num_token_value
    try:
        return _num_token_value(tok)
    except Exception:
        return 0.0


def extract_dialog(payload):
    """Кандидаты по всем сообщениям диалога + контекст диалога."""
    msgs = json.loads(payload)
    buyer_msgs, seller_msgs = [], []
    for mi, m in enumerate(msgs):
        (seller_msgs if m['side'] else buyer_msgs).append((mi, m['text']))
    return msgs, buyer_msgs, seller_msgs


def seller_prices(seller_msgs):
    vals = []
    for _, t in seller_msgs:
        for c in find_candidates(t):
            vals.append(c['value'])
    return vals


def build_rows(df):
    rows = []
    for _, row in df.iterrows():
        msgs, buyer_msgs, seller_msgs = extract_dialog(row.payload)
        n_msgs = len(msgs)
        # индексы сообщений
        seller_idx = [i for i, m in enumerate(msgs) if m['side']]
        buyer_idx = [i for i, m in enumerate(msgs) if not m['side']]
        sp_vals = seller_prices(seller_msgs)
        sp_max = max(sp_vals) if sp_vals else None
        all_spans = []
        cands_per_msg = []
        for bi, mi in enumerate(buyer_idx):
            text = msgs[mi]['text']
            cands = find_candidates(text)
            cands_per_msg.append((mi, text, cands))
            all_spans.extend([c['span'] for c in cands])
        span_cnt = {}
        val_cnt = {}
        for c in [c for _, _, cc in cands_per_msg for c in cc]:
            span_cnt[c['span']] = span_cnt.get(c['span'], 0) + 1
            val_cnt[round(c['value'], 4)] = val_cnt.get(round(c['value'], 4), 0) + 1
        n_cands = len(all_spans)
        all_vals = [c['value'] for _, _, cc in cands_per_msg for c in cc]
        max_val = max(all_vals) if all_vals else None
        buyer_chars = sum(len(t) for _, t in buyer_msgs)
        seller_chars = sum(len(t) for _, t in seller_msgs)
        last_is_buyer = bool(msgs) and (not msgs[-1]['side'])
        gold_value = None
        if 'target' in df.columns and isinstance(row.target, str) and row.target != 'NONE':
            from pricelib import span_value
            try:
                gold_value = span_value(row.target)
            except Exception:
                gold_value = None

        for bi, (mi, text, cands) in enumerate(cands_per_msg):
            n_after_seller = sum(1 for s in seller_idx if s > mi)
            is_last_buyer = (bi == len(buyer_idx) - 1)
            for c in cands:
                start, end, span = c['start'], c['end'], c['span']
                pre = text[max(0, start - 60):start]
                pre_near = text[max(0, start - 25):start]
                post = text[end:end + 45]
                pre_words = re.findall(r'[а-яёА-ЯЁ]+', pre.lower())
                post_words = re.findall(r'[а-яёА-ЯЁ]+', post.lower())
                prev_w = norm_word(pre_words[-1]) if pre_words else ''
                next_w = norm_word(post_words[0]) if post_words else ''
                face_m2 = re.match(r'(?:\d{1,3}(?:[ \u00a0]\d{3})+|\d{1,3}(?:\.\d{3})+|\d{1,3}(?:,\d{3})+|\d+[.,]\d+|\d+)',
                                   span.replace(NBSP, ' '))
                face = _face_value(face_m2.group(0)) if face_m2 else c['value']
                val = c['value']
                rank_desc = sum(1 for v in all_vals if v > val + 1e-9)
                # валюта/масштаб
                sp = span.lower()
                has_cur = bool(re.search(r'₽|руб|р(?![а-яё])|@', sp))
                has_mln = bool(re.search(r'млн|миллион|милион|мильон|лям|лимон|(?<![а-яё\d])м(?![а-яё\d])|мр(?![а-яё])|(?<![а-яё\d])мл(?![а-яё])', sp))
                has_tys = bool(re.search(r'тыс|тыщ|тыч|тсч|(?<![а-яё])т(?![а-яё])|тр', sp))
                has_k = bool(re.search(r'[кkКK]{1,2}(?![а-яё])', sp))
                is_word = c['kind'] == 'word'
                # неявный масштаб: мелкая сумма при крупной цене продавца
                sp_max_f = sp_max or 0
                implied = 1.0
                if val < 1e4 and sp_max_f >= 1e6:
                    implied = 1e6
                elif val < 1e3 and sp_max_f >= 1e5:
                    implied = 1e3
                elif val < 1e4 and row.vertical == 'Realty':
                    implied = 1e3
                elif val < 1e4 and row.vertical in ('Transport', 'Services') and \
                        (sp_max_f >= 2e3 or sp_max_f == 0):
                    implied = 1e3
                val_adj = val * implied
                seller_nums_text = ' '.join(t for _, t in seller_msgs)
                rows.append({
                    'chat_id': row.chat_id,
                    'vertical': row.vertical,
                    'mi': mi,
                    'start': start,
                    'end': end,
                    'span': span,
                    'value': val,
                    'target': getattr(row, 'target', None),
                    # признаки значения
                    'f_logv': math.log10(val + 1),
                    'f_logv_adj': math.log10(val_adj + 1),
                    'f_face_log': math.log10(face + 1),
                    'f_int': float(val == int(val)),
                    'f_bare': float(not (has_cur or has_mln or has_tys or has_k or is_word)),
                    'f_cur': float(has_cur),
                    'f_mln': float(has_mln),
                    'f_tys': float(has_tys),
                    'f_k': float(has_k),
                    'f_word': float(is_word),
                    'f_len': len(span),
                    'f_digits': sum(ch.isdigit() for ch in span),
                    # ранги
                    'f_rank_desc': rank_desc,
                    'f_is_max': float(rank_desc == 0),
                    'f_logv_diff_max': math.log10(val + 1) - math.log10((max_val or 0) + 1),
                    'f_n_cands': n_cands,
                    'f_dup_span': span_cnt.get(span, 1),
                    'f_dup_val': val_cnt.get(round(val, 4), 1),
                    # позиция
                    'f_mi': mi,
                    'f_n_msgs': n_msgs,
                    'f_n_buyer': len(buyer_idx),
                    'f_n_seller_after': n_after_seller,
                    'f_is_last_buyer': float(is_last_buyer),
                    'f_relpos': start / max(1, len(text)),
                    'f_rest_len': min(end and (len(text) - end) or 0, 200),
                    'f_qmark_ahead': float('?' in text[start:]),
                    'f_qmark_after': float(bool(QUESTION_RE.match(post.lstrip()))),
                    # контекст
                    'f_pre_offer': float(bool(BEFORE_OFFER.search(pre_near))),
                    'f_pre_offer_wide': float(bool(BEFORE_OFFER.search(pre))),
                    'f_post_offer': float(bool(AFTER_OFFER.search(post))),
                    'f_intent_near': float(bool(INTENT_NEAR.search(pre_near) or INTENT_NEAR.search(post))),
                    'f_neg_ctx': float(bool(NEGATIVE_CTX.search(pre))),
                    'f_neg_ctx_post': float(bool(NEGATIVE_CTX.search(post))),
                    'f_selling_ctx': float(bool(SELLING_CTX.search(pre_near) or SELLING_CTX.search(post))),
                    'f_past_purchase': float(bool(PAST_PURCHASE.search(pre) or PAST_PURCHASE.search(post))),
                    'f_other_market': float(bool(OTHER_MARKET.search(pre) or OTHER_MARKET.search(post))),
                    'f_credit_ctx': float(bool(CREDIT_CTX.search(pre) or CREDIT_CTX.search(post))),
                    'f_size_ctx': float(bool(SIZE_CTX.search(pre_near) or SIZE_CTX.search(post))),
                    'f_year_ctx': float(bool(YEAR_CTX.search(pre_near) or YEAR_CTX.search(post))),
                    'f_engine_ctx': float(bool(ENGINE_CTX.search(pre_near) or ENGINE_CTX.search(post))),
                    'f_qword_pre': float(bool(QUESTION_WORDS_BEFORE.search(pre))),
                    'f_qword_pre_near': float(bool(QUESTION_WORDS_BEFORE.search(pre_near))),
                    'f_prev_w': prev_w,
                    'f_next_w': next_w,
                    # продавец
                    'f_sp_max_logv': math.log10((sp_max or 0) + 1),
                    'f_echo_seller': float(sp_max is not None and abs(val - sp_max) <= max(1, 0.02 * sp_max)),
                    'f_logv_minus_seller': math.log10(val + 1) - math.log10((sp_max or 0) + 1),
                    'f_ratio_seller': min(val / max(sp_max, 1), 10) if sp_max else 1.0,
                    'f_close_seller': float(sp_max is not None and 0.85 <= val / max(sp_max, 1) <= 1.1),
                    'f_implied_scale': float(implied > 1),
                    'f_span_in_seller': float(span.lower() in seller_nums_text.lower()),
                    # вертикаль
                    'v_goods': float(row.vertical == 'Goods'),
                    'v_transport': float(row.vertical == 'Transport'),
                    'v_realty': float(row.vertical == 'Realty'),
                    'v_services': float(row.vertical == 'Services'),
                    # диалог
                    'f_buyer_chars': min(buyer_chars, 3000),
                    'f_seller_chars': min(seller_chars, 3000),
                    'f_last_is_buyer': float(last_is_buyer),
                    'f_msg_len': min(len(text), 500),
                    'f_q_in_msg': float('?' in text),
                    'gold_value': gold_value,
                })
    return pd.DataFrame(rows)


def m_index(msgs, m):
    return msgs.index(m)


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    for name in ['train', 'val', 'test']:
        df = pd.read_csv(f'data/{name}.csv', dtype={'chat_id': str})
        feats = build_rows(df)
        feats.to_pickle(f'candidates_{name}.pkl')
        print(name, feats.shape, '| dialogs:', feats.chat_id.nunique(),
              '| pos:', (feats.target == feats.span).sum() if 'target' in feats.columns else '-')
