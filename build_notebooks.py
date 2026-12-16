# -*- coding: utf-8 -*-
"""Сборка наглядных ноутбуков из кода проекта."""
import sys
import nbformat as nbf

sys.stdout.reconfigure(encoding='utf-8')
nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


# ============================== 01_EDA ==============================
c1 = nbf.v4.new_notebook()
ed = []
ed.append(nbf.v4.new_markdown_cell(
    '# Разведка: диалоги Авито и разметка цен\n\n'
    'Задача: для каждого диалога найти **максимальную цену, которую сам назвал покупатель**,\n'
    'и вернуть её **ровно в том виде, как она написана в сообщении** (`13 тысяч`, `12,5к`, `1млн 150`).\n'
    'Метрика — посимвольное совпадение, макро-F1 по четырём вертикалям.\n\n'
    '> **Данные не хранятся в репозитории.** Скачайте архив по ссылке из задания и положите\n'
    '> `train.csv`, `val.csv`, `test.csv` в папку `data/` рядом с ноутбуком.'))

ed.append(nbf.v4.new_markdown_cell('## Загрузка данных'))
ed.append(nbf.v4.new_code_cell(
    "import pandas as pd, json, sys, re\n"
    "from collections import Counter\n\n"
    "train = pd.read_csv('data/train.csv', dtype={'chat_id': str})\n"
    "val   = pd.read_csv('data/val.csv',   dtype={'chat_id': str})\n"
    "test  = pd.read_csv('data/test.csv',  dtype={'chat_id': str})\n"
    "for name, df in [('train', train), ('val', val), ('test', test)]:\n"
    "    print(name, df.shape, '| вертикали:', df.vertical.value_counts().to_dict())"))

ed.append(nbf.v4.new_markdown_cell(
    'Покупатель — `side == False`, продавец — `side == True`.\n\n'
    '## Примеры диалогов'))
ed.append(nbf.v4.new_code_cell(
    "def show(row, limit=6):\n"
    "    print('chat_id:', row.chat_id, '| vertical:', row.vertical,\n"
    "          '| target:', repr(row.get('target', None)))\n"
    "    for m in json.loads(row.payload)[:limit]:\n"
    "        who = 'SELLER' if m['side'] else 'BUYER '\n"
    "        print(f'  {who}:', (m['text'] or '')[:160].replace(chr(10), ' | '))\n\n"
    "for _, r in train.head(4).iterrows():\n"
    "    show(r)\n"
    "    print('-' * 80)"))

ed.append(nbf.v4.new_markdown_cell(
    '## Как устроен таргет\n\n'
    'Около **2/3 диалогов — NONE** (покупатель не назвал свою цену).\n'
    'Таргет с ценой — это вырезанный из сообщения покупателя фрагмент:\n'
    'число + масштаб (`к`, `тыс`, `млн`, `тр`) + валюта, без «за/до/максимум» и знаков вопроса.'))
ed.append(nbf.v4.new_code_cell(
    "prices = train.target[train.target != 'NONE']\n"
    "print('NONE:', (train.target == 'NONE').sum(), '| цена:', len(prices))\n"
    "print()\n"
    "print('Топ-15 таргетов:')\n"
    "for v, c in Counter(prices).most_common(15):\n"
    "    print(f'{c:5d}  {v!r}')"))

ed.append(nbf.v4.new_markdown_cell('## Разнообразие форматов: масштабы, валюта, диапазоны'))
ed.append(nbf.v4.new_code_cell(
    "print('— с масштабом/буквами —')\n"
    "letters = prices[prices.str.contains(r'[а-яА-Яa-zA-Z]', regex=True)]\n"
    "for v, c in Counter(letters).most_common(12):\n"
    "    print(f'{c:4d}  {v!r}')\n"
    "print()\n"
    "print('— с валютой —')\n"
    "cur = prices[prices.str.contains(r'р$|₽$|руб', regex=True)]\n"
    "for v, c in Counter(cur).most_common(10):\n"
    "    print(f'{c:4d}  {v!r}')\n"
    "print()\n"
    "print('— диапазоны (в эталоне — верхняя граница) —')\n"
    "dash = prices[prices.str.contains(r'[-—–]', regex=True)]\n"
    "print(list(dash[:12]))"))

ed.append(nbf.v4.new_markdown_cell(
    '## Контекст в сообщениях\n\n'
    'Посмотрим, как таргет «сидит» в тексте: обычно сразу после `за`, перед `отдадите/заберу`,\n'
    'или это бюджет (`бюджет 4000`, `максимум 12 тысяч`). Это подсказки для классификатора.'))
ed.append(nbf.v4.new_code_cell(
    "def find_span(row):\n"
    "    t = row.target\n"
    "    for m in json.loads(row.payload):\n"
    "        if m['side']:\n"
    "            continue\n"
    "        start = 0\n"
    "        while True:\n"
    "            p = m['text'].find(t, start)\n"
    "            if p < 0:\n"
    "                break\n"
    "            pre, post = m['text'][p-1:p], m['text'][p+len(t):p+len(t)+1]\n"
    "            if not (pre.isdigit() or pre.isalpha() or pre == '.') and not (post.isdigit() or post.isalpha()):\n"
    "                a, b = max(0, p-40), min(len(m['text']), p+len(t)+40)\n"
    "                return m['text'][a:p] + '[' + t + ']' + m['text'][p+len(t):b]\n"
    "            start = p + 1\n"
    "    return None\n\n"
    "found = [(r.target, find_span(r)) for _, r in train[train.target != 'NONE'].head(300).iterrows()]\n"
    "found = [f for _, f in found if f]\n"
    "import random; random.seed(1)\n"
    "for f in random.sample(found, 15):\n"
    "    print('•', f.replace(chr(10), ' | '))"))

ed.append(nbf.v4.new_markdown_cell(
    '## Выводы\n\n'
    '- Таргет извлекается из сообщений **покупателя** (side=False); ~97% таргетов — точные подстроки.\n'
    '- Форматы сумм очень разнообразны, нужен аккуратный парсер: `500`, `12,5к`, `30 тыс`,\n'
    '  `1млн 150`, `5тр`, `300000т.р`, `два пятьсот`, `1 мр`, диапазоны.\n'
    '- Основная сложность — не найти числа, а **отличить настоящее предложение покупателя**\n'
    '  от скидки, доставки, объёма двигателя, размеров и цен «в другом месте».\n'
    '- ~10% золота — не максимум по «наивному» значению: масштаб иногда неявный\n'
    '  (`2,2` = 2.2 млн для машины), это надо вытягивать из контекста.'))
c1['cells'] = ed

# ============================== 02_SOLUTION ==============================
c2 = nbf.v4.new_notebook()
sl = []
sl.append(nbf.v4.new_markdown_cell(
    '# Решение: кандидаты → классификация → ансамбль → answer.csv\n\n'
    'Пайплайн:\n'
    '1. Регэкспы вырезают **кандидаты-цены** из сообщений покупателя (реколл золота ≈ 97%).\n'
    '2. **LightGBM** (3 сида) оценивает кандидатов по ручным признакам: значение, масштаб,\n'
    '   позиция в диалоге, слова-индикаторы, связь с ценой продавца.\n'
    '3. **BIO-таггер rubert-tiny2** (файнтюн) тем же контекстом «скорит» тех же кандидатов.\n'
    '4. Финальный скор — среднее двух моделей; ответ — самый вероятный кандидат при скоре ≥ порога, иначе NONE.\n\n'
    'Локальное качество на val: **macro-F1 ≈ 0.82**.'))

sl.append(nbf.v4.new_markdown_cell(
    '## 1. Библиотека извлечения кандидатов `pricelib.py`\n\n'
    'Что умеет парсер:\n'
    '- числа: `500`, `12,5`, `30.000`, `1 000 000`, `5,500,000`, `1’850`;\n'
    '- масштабы: `к/К`, `т`, `тыс`, `тыщ`, `тр/т.р.`, `млн`, `лям`, `м`, `мр` (+опечатки `тсч`, `тыч`);\n'
    '- валюты: `₽`, `р`, `руб`, `@`; ставки `/мес`, `в месяц`;\n'
    '- диапазоны — берём верхнюю границу (`100000-110000₽` → `110000₽`);\n'
    '- составные суммы (`1млн 150`), склейки (`8000можно`, `2м 400`), прописные числа;\n'
    '- защита от дат (`08.08`), годов (`2018 год`), размеров (`40х40`), процентов.'))
sl.append(nbf.v4.new_code_cell(
    "%%writefile pricelib.py\n" + open('pricelib.py', encoding='utf-8').read()))

sl.append(nbf.v4.new_markdown_cell('## 2. Проверка реколла кандидатов на train'))
sl.append(nbf.v4.new_code_cell(
    "import json, pandas as pd, sys\n"
    "sys.path.append('.')\n"
    "from pricelib import find_candidates\n\n"
    "train = pd.read_csv('data/train.csv', dtype={'chat_id': str})\n"
    "hit = tot = 0\n"
    "for _, row in train[train.target != 'NONE'].iterrows():\n"
    "    texts = []\n"
    "    for m in json.loads(row.payload):\n"
    "        if not m['side']:\n"
    "            texts += [c['span'] for c in find_candidates(m['text'])]\n"
    "    tot += 1\n"
    "    hit += row.target in texts\n"
    "print(f'золотой таргет найден среди кандидатов: {hit}/{tot} = {hit/tot:.1%}')"))

sl.append(nbf.v4.new_markdown_cell(
    '## 3. Признаки кандидатов `features.py`\n\n'
    'На каждого кандидата: лог значения и «лица», флаги масштаба/валюты, ранг по значению в диалоге,\n'
    'позиция сообщения, слова вокруг суммы (за / до / максимум / бюджет / скидка / доставка...),\n'
    'соотношение с максимальной ценой продавца, вертикаль. Частотный энкодинг соседних слов.'))
sl.append(nbf.v4.new_code_cell(
    "%%writefile features.py\n" + open('features.py', encoding='utf-8').read()))
sl.append(nbf.v4.new_code_cell(
    "python features.py  # собирает candidates_train/val/test.pkl"
    .replace('python features.py', '!python features.py')))

sl.append(nbf.v4.new_markdown_cell(
    '## 4. LightGBM: обучение и выбор стратегии\n\n'
    'Целевая метрика несимметрична: лишняя цена и пропуск одинаково портят F1.\n'
    'Порог подбираем на val; кандидат с максимальным скором либо выдаётся, либо NONE.'))
sl.append(nbf.v4.new_code_cell(
    "%%writefile train_model.py\n" + open('train_model.py', encoding='utf-8').read()))
sl.append(nbf.v4.new_code_cell(
    "!python train_model.py\n"
    "# baseline max-value ≈ 0.54, один LGBM ≈ 0.80-0.81"))

sl.append(nbf.v4.new_markdown_cell(
    '## 5. BIO-таггер rubert-tiny2\n\n'
    'Диалог превращаем в строку с префиксами `B:`/`S:` (покупатель/продавец),\n'
    'спаны цены размечаем тегами B/I только в сообщениях покупателя.\n'
    'На CPU 3 эпохи по 19876 диалогам занимают ~1.5 часа.\n'
    'При инференсе модель оценивает вероятность «это цена» для тех же регэксп-кандидатов.'))
sl.append(nbf.v4.new_code_cell(
    "%%writefile train_bert.py\n" + open('train_bert.py', encoding='utf-8').read()))
sl.append(nbf.v4.new_code_cell(
    "# обучение (тяжёлая ячейка, ~1.5 часа на CPU)\n"
    "!python train_bert.py\n"
    "# инференс: скоринг кандидатов на val и test\n"
    "!python infer_bert.py bert_model_ep2"))

sl.append(nbf.v4.new_markdown_cell(
    '## 6. Ансамбль и пороги\n\n'
    'BERT видит контекст лучше (кредит, «хотя бы за», неявные миллионы), LGBM — структуры и позиции.\n'
    'Лучший оператор — обычное среднее; `max` и noisy-OR хуже держат precision.\n\n'
    '**Пример ошибки, которая поменяла подход.** На val у пары диалогов LGBM и BERT\n'
    'столь же уверенно disagree\'ились: `«Можно смотреть 9,300 ( у нас ипотека)»` — LGBM дал 0.013\n'
    '(для него это «мелочь»), BERT — 0.98 (видит намерение купить). Среднее 0.5/0.5\n'
    'попадало ровно на границу порога → теряли цену. Отсюда решения: усреднение по 3 сидам\n'
    'LGBM против недетерминизма, обычное среднее вместо `max`/noisy-OR,\n'
    'и фича неявного масштаба (мелкая сумма при цене продавца в миллионах — это тысячи/миллионы).\n'
    'Аналогично `«Ищу 40-45 кВ»` (квадратные метры, а не «45 тысяч») добавил заглавные буквы\n'
    'в граничные регэкспы и фичу `size_ctx`.'))
sl.append(nbf.v4.new_code_cell(
    "%%writefile tune_ops.py\n" + open('tune_ops.py', encoding='utf-8').read()))
sl.append(nbf.v4.new_code_cell(
    "!python tune_ops.py\n"
    "# mean(lgbm_avg, bert): macro ≈ 0.823 на val"))

sl.append(nbf.v4.new_markdown_cell(
    '## 7. Финальный ответ\n\n'
    'Обучаемся уже на train+val (порог 0.61 взят с val), предсказываем test и пишем answer.csv.\n'
    'CSV: UTF-8, заголовок `chat_id,target_price`, поля с запятой — в кавычках (pandas сам), NONE заглавными.'))
sl.append(nbf.v4.new_code_cell(
    "%%writefile make_answer.py\n" + open('make_answer.py', encoding='utf-8').read()))
sl.append(nbf.v4.new_code_cell(
    "!python make_answer.py --out answer.csv"))
sl.append(nbf.v4.new_code_cell(
    "import pandas as pd\n"
    "df = pd.read_csv('answer.csv', dtype={'chat_id': str}, keep_default_na=False)\n"
    "assert len(df) == 3349 and df.chat_id.nunique() == 3349\n"
    "print(df.target_price.value_counts().head(8))\n"
    "df.head(8)"))

sl.append(nbf.v4.new_markdown_cell(
    '## Что отсекается (типичные ловушки)\n\n'
    '- скидки/доставка/доплаты: «скиньте 500», «доставка 400»;\n'
    '- объёмы двигателей `2.0`, размеры `45 кВ`, годы `2018 год`;\n'
    '- цены «в другом месте»: «я за 900 нашёл уже»;\n'
    '- пересказ цены продавца без своего предложения (пример из условия → NONE).\n\n'
    '## Разбор ошибок\n\n'
    '`analyze_final.py` — FP/FN/wrong-span по вертикалям; `check_miss.py` — золото,\n'
    'не найденное кандидатами; `vertical_thr.py` — пороги по вертикалям.'))

sl.append(nbf.v4.new_markdown_cell(
    '## Как запустить с нуля\n\n'
    '```bash\n'
    'pip install -r requirements.txt\n'
    '# скачать архив из задания и разложить train/val/test.csv в data/\n'
    'python features.py                      # кандидаты и признаки (~2 мин)\n'
    'python train_bert.py                    # BIO-таггер, CPU ~1.5 часа\n'
    'python infer_bert.py bert_model_ep2     # скоринг кандидатов на val/test (~5 мин)\n'
    'python make_answer.py --out answer.csv  # обучение на train+val и предсказание\n'
    '```\n\n'
    'Быстрый путь без BERT (quality ≈ 0.80 вместо ≈ 0.82):\n'
    '`python make_answer.py --no-bert --out answer.csv`\n\n'
    '## Как проверялось качество до отправки\n\n'
    '- Метрика воспроизведена 1-в-1 по условию: F1 по посимвольному совпадению на каждой\n'
    '  вертикали, макро-F1 = среднее четырёх (`macro_f1_from_answers` в `train_model.py`).\n'
    '- Все пороги, веса и операторы ансамбля подобраны **только на val**, train отдельно;\n'
    '- Финальная модель дообучается на train+val с фиксированным порогом с val.\n'
    '- Итог на val: mean(LGBM×3 сида, BERT), порог 0.61 → macro-F1 ≈ 0.823\n'
    '  (Goods 0.89 / Transport 0.92 / Realty 0.83 / Services 0.65); бейслайн «максимум по значению» ≈ 0.54.'))
c2['cells'] = sl

nbf.write(c1, '01_eda.ipynb')
nbf.write(c2, '02_solution.ipynb')
print('notebooks written')
