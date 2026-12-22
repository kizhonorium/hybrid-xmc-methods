# liu2017xmlcnn — XML-CNN: перша глибока модель XMTC (CNN + динамічний max-pooling + bottleneck + BCE над усіма мітками, без структури)

**Бібл.:** Liu J., Chang W.-C., Wu Y., Yang Y. Deep Learning for Extreme Multi-label Text Classification. SIGIR 2017, pp. 115–124. DOI: 10.1145/3077136.3080834 · статус: verified (DBLP conf/sigir/LiuCWY17, Crossref strong)
**Повний текст:** недоступний (немає lit/text/liu2017xmlcnn.txt і PDF у lit/pdf; картка — з індексу lit/index.json [abstract, notes] і з вторинних таблиць у картках chang2020xtransformer, jiang2021lightxml, wydmuch2018extremetext, liang2024mhe).

## 1. Проблема, яку розв'язує
До 2017 XMTC розв'язували деревами (FastXML/PfastreXML), вбудовуваннями (SLEEC) і лінійними OvA на розріджених TF-IDF ознаках; глибокі CNN для тексту (Kim 2014) не масштабувалися на 10^5–10^6 міток через вихідний шар і не використовували мультимітковість. XML-CNN — «First deep-learning approach to extreme multi-label text classification» (index: abstract).

## 2. Метод (за анотацією індексу)
Згортковий енкодер над послідовністю слів з **динамічним max-pooling** (кілька ділянок замість одного максимуму — зберігає позиційну інформацію довгих документів), **вузький прихований шар (bottleneck)** між ознаками та вихідним шаром (зменшує L×d параметри до L×h + h×d) і **BCE над усіма L мітками** як плоский OvA-вихід (index: abstract). Жодної структури над мітками, жодного семплінгу — повний вихідний шар. Порівняно з 7 методами на 6 колекціях «with up to 670K labels» (index: abstract). Гібридизації немає: один нейронний енкодер + плоска голова.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | none | text | stated (анотація: BCE over all labels) |
- **P=none** — вихід — повний шар над усіма L мітками (index: abstract).
- **G=none** — жодної таксономії чи навченої структури.
- **R=0** — структура відсутня; це референсна «нульова» точка глибокого XMC, від якої AttentionXML і X-Transformer повернули дерева міток (index: description_uk).
- **W=none** — жодного зважування/пропенсіті.
- **M=text** — Wikipedia, Amazon, EUR-Lex (index: abstract; вторинні таблиці).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| Eurlex-4K, Wiki10-31K, AmazonCat-13K | — | — | результати XML-CNN у chang2020xtransformer, Table 3, p. 7 (числа з AttentionXML [32, Table 3]) |
| Wiki-500K | 501 070 (стандартна колекція; за liang2024mhe, Table 11, p. 20) | «over 2 million documents» (index: abstract) | результати XML-CNN у wydmuch2018extremetext, Table 1, p. 9 |
| Amazon-670K | 670 091 (стандартна; за jiang2021lightxml, Table 2, p. 6) | — | результати XML-CNN у wydmuch2018extremetext, Table 1, p. 9; jiang2021lightxml, Table 3, p. 6 |
**max_L:** 670 000 (index: abstract — number of labels is up to 670,000 (парафраз, не дослівно — index: notes (OpenAlex abstract paraphrase, not verified against the original)); точне значення власної таблиці статті не перевірено; стандартна Amazon-670K має 670 091 міток за jiang2021lightxml Table 2, p. 6). L_unit: плоскі мітки.

## 5. Метрики та ключові числа (усі — вторинні)
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@3 / P@5, XML-CNN (AttentionXML 87.12 / 73.99 / 61.92) | 75.32 / 60.14 / 49.21 | Eurlex-4K | chang2020xtransformer, Table 3, p. 7 |
| P@1 / P@3 / P@5, XML-CNN | 81.41 / 66.23 / 56.11 | Wiki10-31K | chang2020xtransformer, Table 3, p. 7 |
| P@1 / P@3 / P@5, XML-CNN | 93.26 / 77.06 / 61.40 | AmazonCat-13K | chang2020xtransformer, Table 3, p. 7 |
| P@1 / P@5, XML-CNN (Parabel 66.12 / 36.45; DiSMEC 70.20 / 39.70) | 59.85 / 29.81 | Wiki-500K | wydmuch2018extremetext, Table 1, p. 9 |
| P@1 / P@5, XML-CNN (Parabel 41.59 / 33.85; DiSMEC 45.37 / 36.96) | 35.39 / 32.64 | Amazon-670K | wydmuch2018extremetext, Table 1, p. 9 |
| P@1 / P@3 / P@5, XML-CNN (перезапуск AttentionXML) | 33.41 / 30.00 / 27.42 | Amazon-670K | jiang2021lightxml, Table 3, p. 6; liang2024mhe, Table 2, p. 8 |
| «not scalable on Wiki-500K» (перезапуск AttentionXML) | — | Wiki-500K | chang2020xtransformer, Table 3 caption, p. 7 |

## 6. Що бере огляд
- §5 (еволюція): 2017 — стартова точка «плоского» глибокого XMC; далі AttentionXML (2019, PLT + BiLSTM-attention) і X-Transformer (2020) повертають дерева міток у нейронні моделі — ключова розвилка (index: description_uk).
- §7.4 / T6: ⟨none, none, 0, none, text⟩, hybrid=false; bottleneck-шар успадкований LightXML (jiang2021lightxml, p. 4).
- §7.8 / T7: вартість повного вихідного шару O(L×h) з bottleneck h — без чисел (текст недоступний).
- §11 / T10: 6 колекцій, до 670K міток (abstract).
- §12 / §13 / T13: два різні набори чисел XML-CNN на Amazon-670K — 35.39 / 32.64 (P@1/P@5; wydmuch2018extremetext Table 1, p. 9, ймовірно з оригінальної статті) vs 33.41 / 27.42 (AttentionXML-перезапуск, успадкований LightXML і MHE); на Wiki-500K — 59.85 / 29.81 у extremeText проти «not scalable» у X-Transformer/LightXML. Готовий кейс для T13.

## 7. Цитати ≤15 слів
- number of labels is up to 670,000 (парафраз, не дослівно — index: notes (OpenAlex abstract paraphrase, not verified against the original)) (index: notes, з анотації OpenAlex — не перевірено за оригіналом)

## 8. Розбіжності, застереження, зв'язки
- Індексна підказка ⟨none, none, 0, none, text⟩ підтверджується анотацією («binary cross-entropy over all labels»); конфлікту немає.
- Повного тексту немає: архітектурні деталі (розміри фільтрів, h, кількість pooling-ділянок), таблиця датасетів і власні числа не перевірені; RCV1 у наборі колекцій — за пам'яттю, не підтверджено.
- max_L: індекс 670 000 (анотація); точне 670 091 — лише за стандартною статистикою колекції в інших картках.
- Код: не перевірено → code_available=null.
- Зв'язки: you2019attentionxml (наступник, джерело перезапущених чисел), chang2020xtransformer (співавтори Chang, Yang), jiang2021lightxml (bottleneck), wydmuch2018extremetext (перші незалежні цифри).
