# jung2023xlgen — XLGen: генерація міток під керівництвом кластерів (seq2seq T5 + K-means над мітками; кластер-ID генерується перед мітками)

**Бібл.:** Jung T., Kim J.-K., Lee S., Kang D. Cluster-Guided Label Generation in Extreme Multi-Label Classification. EACL 2023 (main). DOI: 10.18653/v1/2023.eacl-main.122 · arXiv: 2302.09150 · статус: verified (Crossref)
**Повний текст:** прочитано повністю (анотація, §1–6, Табл. 1–4, 8, додатки A.1–A.3, A.7; сторінки за arXiv v1)

## 1. Проблема, яку розв'язує
Класифікаційні XMC-моделі «poorly perform for tail labels and often ignore the semantic relations among labels» — трактують «Wikipedia» і «Wiki» як незалежні мітки (Abstract, p. 1). Три вади формулювання «класифікація»: (i) довгий хвіст — лише кілька міток мають достатньо позитивів (§1, p. 1–2; Fig. 2a — гістограми EURLex/Wiki10); (ii) припущення незалежності міток у one-by-one / label-powerset, тоді як користувацькі теги залежні; (iii) анотація неповна — positive-unlabeled (PU) режим (§1, p. 1). Класифікаційні SOTA «partition label space to the scalable subsets via hierarchical clustering» (Parabel, PLT, AttentionXML, X-Transformer, PECOS), «However, they still suffer from predicting tail or unseen labels» (§2, p. 2).

## 2. Метод
XMC переформульовано як генерацію тексту міток (XLGen): донавчання T5 (T5-large для EURLex-4K і Wiki10-31K, T5-base для AmazonCat-13K і Wiki-500K; A.2, p. 12) із входом «MultiLabel: текст» і виходом — послідовність текстів міток, **відсортованих за спаданням частоти** (§3.1, p. 4); вивід — beam search 5 (§4.1, p. 5). Пере-обчислені кластери: ознака мітки = усереднене T5-вкладення її позитивних документів (за Chang et al. 2020), K-means на них дає матрицю «мітка→кластер» (§3, p. 4; Fig. 4); один плоский рівень, кількість кластерів підбирається з {10,20,…,100} (A.2, p. 12; Table 8: BCL 80/80/60/80, MCG 20/20/20/20 для EURLex/AmazonCat/Wiki10/Wiki-500K), «around 30 containing 1024 labels for Wiki10-31K on average» (§5.3, p. 7). Дві архітектури: **XLGen-BCL** — додатковий шар мультикластерного передбачення (бінарний вектор по k кластерах, BCE на прихованих станах енкодера), ціль L = L_xent + λ·L_bce (eq. 1, §3.2, p. 4); кластери на виводі НЕ використовуються. **XLGen-MCG** — мультизадачне донавчання: задача 2 «MultiCluster: текст → послідовність ID позитивних кластерів», задача 1 «MultiLabel: текст ; ID кластерів → мітки»; на виводі згенеровані ID кластерів додаються до входу генерації міток (§3.3, p. 4). Гібридизація: seq2seq-PLM (T5) + явний навчений K-means-індекс міток як названий компонент; у MCG розбиття є частиною цільової послідовності. Порівняння з AttentionXML, XR-Transformer, XR-Linear без ансамблів (§4.1, p. 4–5).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 4 | label-features | text | inferred (P, R, W) / stated (G, M) |
- **P=disjoint** — K-means із жорстким призначенням: «label-cluster assignment matrix» (§3, p. 4), один плоский рівень (не дерево); кожна мітка в одному кластері.
- **G=learned** — «We compute label clusters using K-Means algorithm» над усередненими T5-вкладеннями позитивних документів (§3, p. 4; A.7, p. 15); зовнішньої таксономії немає, мітки — теги користувачів.
- **R=4** (для XLGen-MCG, головна конфігурація «cluster-guided generation»): вивід сам є структурною сутністю — модель генерує послідовність ID кластерів, які потім умовлюють генерацію міток (§3.3, p. 4). Вторинно **R=3** для XLGen-BCL — кластерна приналежність є лише зваженим (λ) допоміжним доданком втрат (eq. 1, §3.2, p. 4) і не впливає на вивід.
- **W=label-features** (найближче) — механізм хвоста: мітки генеруються як текст пред-навченою LM, тож семантично близькі мітки («Wikipedia»/«Wiki») ділять параметри (Abstract; §3, p. 4); плюс упорядкування цілі за частотою (§3.1, p. 4; §5.1, p. 7). Жодного reweighting/propensity. Підказка індексу — none; див. §8.
- **M=text** — EURLex-4K, AmazonCat-13K, Wiki10-31K, Wiki-500K (Table 1, p. 4).

## 4. Датасети й масштаб
| Колекція | L (|L_seen| + |L_unseen|) | N train / test | Джерело |
|---|---|---|---|
| EURLex-4K | 2 473 + 155 = 2 628 | 15 449 / 3 865 | Table 1, p. 4 |
| AmazonCat-13K | 13 275 + 0 | 1 186 239 / 306 782 | Table 1, p. 4 |
| Wiki10-31K | 21 060 + 991 = 22 051 | 14 146 / 6 616 | Table 1, p. 4 |
| Wiki-500K | 498 152 + 917 = 499 069 | 1 779 881 / 769 421 | Table 1, p. 4 |
**max_L:** 499 069 (Table 1, p. 4: |L_seen| 498 152 + |L_unseen| 917; L_unit: мітки, що трапляються у train∪test, — НЕ номінальні 501 070 репозиторію; текст називає колекцію «500K labels», §4.1, p. 4).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Micro / Macro F1, XLGen-MCG (AttentionXML 53.6 / 21.0; XR-Transformer 30.5 / 7.8) | 55.4 / 33.6 | Wiki-500K | Table 2, p. 5 |
| Micro / Macro F1, XLGen-base | 55.1 / 35.0 | Wiki-500K | Table 2, p. 5 |
| Micro / Macro F1, XLGen-MCG (AttentionXML 70.1 / 30.0) | 71.8 / 46.4 | AmazonCat-13K | Table 2, p. 5 |
| Micro / Macro F1, XLGen-BCL (AttentionXML 59.9 / 24.9) | 60.7 / 28.4 | EURLex-4K | Table 2, p. 5 |
| Micro / Macro F1, XLGen-base (AttentionXML 37.3 / 4.6) | 37.6 / 9.9 | Wiki10-31K | Table 2, p. 5 |
| Macro F1 на хвості, 0-shot / 1-shot, XLGen-MCG (AttentionXML 0.0 / 1.3) | 23.7 / 25.5 | Wiki-500K | Table 3, p. 5 |
| Macro F1 на хвості, 0-shot / 1-shot, XLGen-MCG (AttentionXML 0.0 / 0.2) | 11.1 / 8.1 | Wiki10-31K | Table 3, p. 5 |
| Macro F1 на хвості, 0-shot / 1-shot, XLGen-MCG | 4.5 / 2.7 | EURLex-4K | Table 3, p. 5 |
| Macro F1 у PU-режимі (50 % дефіциту міток), XLGen-MCG (AttentionXML 18.7 / 1.3 / 11.3) | 21.2 / 10.1 / 32.7 | EURLex / Wiki10 / Wiki-500K | Table 4, p. 5 |
| Оптимальна кількість кластерів BCL / MCG | 80 / 20 (Wiki-500K) | — | Table 8, p. 12 |
| Параметри T5-base / T5-large; batch size 1; один прогін | 220M / 770M | — | A.2, p. 12 |
Метрики: micro/macro F1 (ранжувальні P@k визнано непридатними для генерації, бо порядок ≠ упевненість; §4.2, p. 5); F@k лише в A.4 (Table 10, p. 13). Формальної складності не наведено.

## 6. Що бере огляд
- §7.7 (генеративні/LLM): перша демонстрація, що розбиття простору міток корисне і в генеративній парадигмі — не як індекс швидкості, а як частина цільової послідовності (кластер → мітки). Тезa: генерація тексту міток знімає незалежність міток і дає ненульовий macro-F1 на 0-shot мітках (Table 3), чого класифікаційні розбиття (AttentionXML/XR-*) не дають.
- §6 / T6: ⟨disjoint, learned, 4, label-features, text⟩; hybrid=true (seq2seq-PLM + K-means-розбиття міток); partition_pipeline=true (MCG); max L = 499 069.
- §8.5 / T9: розбиття плоске K-means по усереднених T5-вкладеннях позитивних документів (джерело подібності — те саме, що у X-Transformer/PECOS); без заданої таксономії; баланс не контролюється; m=1; k∈{10..100} за dev; вплив на хвіст — Table 3 (MCG ≥ base на 0-shot у всіх трьох колекціях).
- §9 (хвіст): macro-F1 на 0-/1-shot мітках і PU-режим; упорядкування за частотою vs інверсне — компроміс micro/macro (§5.1, p. 7); перетасування (GROOV) руйнує ко-окуренції.
- §12 / T12: micro/macro F1 замість P@k — припущення «модель повертає множину, а не ранжування» (§4.2, p. 5); тренд «generative ⇒ F1» важливий для T12.
- §11 / T10: чотири колекції з |L_unseen| (частка нульових міток: Wiki10-31K 991/22 051 ≈ 4.5 %; Wiki-500K 917/499 069 ≈ 0.2 %; Table 1, p. 4).
- §13: масштабна межа генерації — T5 із batch size 1 і одним прогоном (A.2, p. 12); наступники (ICXML, LMTX) обходять вартість LLM на виводі.

## 7. Цитати ≤15 слів
- «guide label generation using label cluster information to hierarchically generate lower-level labels» (Abstract, p. 1)
- «existing classification-based models poorly perform for tail labels» (Abstract, p. 1)
- «However, they still suffer from predicting tail or unseen labels» (§2, p. 2, про кластерні XMC)
- «the predicted cluster IDs are appended to Input1 for the final label generation» (§3.3, p. 4)
- «we sort the target labels in decreasing order of the frequencies» (§3.1, p. 4)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨disjoint, learned, 4, none, text⟩; текст підтверджує P/G/R/M. W перекодовано з none у label-features (найближче): явного зважування немає, але весь аргумент про хвіст спирається на генерацію тексту міток PLM (семантична спільність міток) і частотне впорядкування; альтернативне прочитання W=none залишаю на кодувальний прохід.
- R=4 стосується XLGen-MCG; XLGen-BCL — R=3 (допоміжна втрата). Найкращий варіант різниться між колекціями (Table 2: BCL на EURLex, MCG на AmazonCat/хвості), отже «cluster guidance» дає стабільний виграш головно на macro-F1 і на хвості, а на micro-F1 — у межах ~0.5.
- max_L: індекс — null; Table 1 дає 498 152 + 917 = 499 069 для Wiki-500K (мітки у train∪test), тоді як стандартна Wiki-500K має 501 070 — одиниця виміру відрізняється, тому НЕ зводити до 501 070 у T13.
- Числа XR-Transformer/XR-Linear у Table 2 (напр. 30.5 micro-F1 на Wiki-500K проти 53.6 у AttentionXML) суперечать звичному порядку за P@k; автори переводять оцінки в [0,1] «sigmoid post processor» і порогують (A.1, p. 12; §4.2, p. 5) — F1 із порогом чутливий до калібрування, тож зіставлення з іншими статтями некоректне (T13).
- Кластеризація: K-means vs агломеративна і T5 vs TF-IDF — «similar or slightly better», обрано K-means + T5 через вартість/розмірність (A.7, p. 15). «Ієрархічно» в анотації означає два рівні (кластер → мітка), а не глибоке дерево.
- Зв'язки: GROOV (Simig et al. 2022) — T5-генерація без кластерів і з перетасуванням, гірша (§2, p. 2; §5.1, p. 7); GPT-3 in-context (A.3, p. 12; Table 5, p. 6) — слабший за донавчання; наступники в §7.7: ICXML (zero-shot генерація кандидатів + reranking), LMTX (LLM-учитель), chen2025hmg (генерація з обмеженням рівнів заданої таксономії).
- Код: https://github.com/alexa/xlgen-eacl-2023 (Abstract, p. 1) → code_available=true.
