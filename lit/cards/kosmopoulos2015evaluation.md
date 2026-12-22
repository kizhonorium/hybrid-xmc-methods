# kosmopoulos2015evaluation — Evaluation Measures for Hierarchical Classification: a unified view and novel approaches (pair-based vs set-based; MGIA та LCA-P/R/F; LSHTC до 325 056 категорій)

**Бібл.:** Kosmopoulos A., Partalas I., Gaussier E., Paliouras G., Androutsopoulos I. Evaluation measures for hierarchical classification: a unified view and novel approaches. Data Mining and Knowledge Discovery 29(3), pp. 820–865, 2015 (online 2014). DOI: 10.1007/s10618-014-0382-x; читано arXiv:1306.6802v2 (1 Jul 2013) · статус: verified (Crossref)
**Повний текст:** прочитано (arXiv v2, 40 с.: анотація, §1–5, Tables 9–10, вибірково §2.2–2.4, §3.7, §4.1, §4.3; Tables 11–27 — лише за підписами)

## 1. Проблема, яку розв'язує
Метричний огляд + дві нові міри, не класифікатор. Плоскі міри «are not appropriate for HC» (§2.2, p. 4): помилка в іншому піддереві тяжча, ніж у сусідній вузол. П'ять проблемних випадків (Fig. 2, pp. 4–5): (a) over-specialization (прогноз — нащадок істини), (b) under-specialization (прогноз — предок), (c) alternative paths (у DAG кілька шляхів), (d) pairing problem (мультимітковість: які пари істина/прогноз порівнювати), (e) варіант pairing. Групи: pairing-проблеми {d, e} і distance-проблеми {a, b, c}. Мотивація масштабу: «flat classification algorithms are ill-equipped to address large scale problems with hundreds of thousands of hierarchically related classes» (§1, p. 2).

## 2. Метод (уніфікований погляд і нові міри)
**Pair-based** (§2.3): вартість κ_ij пар (прогноз, істина), пошук пар — задача мінімальної вартості потоку (flow network, §2.3.1, Fig. 3; Integrality Theorem гарантує цілочисельні пари); існуючі — Dekel 2004 (tree-induced error), Sun & Lim 2001, **GIE** (Graph Induced Error, LSHTC2; «best matching pairs… both tree and DAG», p. 12), який у мультимітковості не справляється з pairing ⇒ запропоновано **MGIA** (Multi-label Graph Induced Accuracy, §2.3.3), де клас може брати участь у кількох парах. **Set-based** (§2.4): дві фази — доповнення множин Y, Ŷ (предками: Kiritchenko 2005, Struyf 2005, Cai & Hofmann 2007 — eq. 2–3; нащадками: Ipeirotis 2001; предками з відсіканням: Cesa-Bianchi 2006 — eq. 4–5, «introduces some tolerance to over-specialization», p. 14), потім операції над множинами (перетин → hP/hR/hF, симетрична різниця → l_Δ). Вада hP/hR: «Adding all the ancestors has the undesirable effect of over-penalizing errors that happen to nodes with many ancestors» (§2.4.2, p. 15) ⇒ **LCA-P/R/F**: LCA(n1,n2) — найнижчий спільний предок (Def. 1; у DAG — множина через найкоротші шляхи, Def. 2–3), Y_aug/Ŷ_aug будуються з вузлів на pathsmin від класів до їхніх LCA щодо протилежної множини (графи G^ex_t, G^ex_p, Def. 5, Fig. 9, p. 17), далі P_LCA/R_LCA/F_LCA як precision/recall на доповнених множинах. §3 — вісім кейс-стаді (pairing, alternative paths, multiple path counting, very distant predictions з пороговою модифікацією §3.5, over/under-specialization); Table 9 (p. 29) — зведення: LCA-F ✔ для alternative paths/over/under-spec./pairing/multiple-path; long-distance — лише зі змінами (*). §4 — емпірика на системах LSHTC2/3: ранги за плоскою accuracy відрізняються від ієрархічних, і «the rankings also differ between hierarchical measures» (§4.3, p. 32; Kendall τ у Tables 12, 15, 18, 21, 24, 26). Інструмент HEMKit (fn. 4, p. 22).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | n/a (is_method=false; метрики) |
Для нашого §12: усі міри припускають ЗАДАНУ ієрархію (дерево або DAG) і мультимітковість; жодна не містить частотного члена.

## 4. Датасети й масштаб
| Колекція | L (#cats) | N train / test | multi-label factor | max depth | Джерело |
|---|---|---|---|---|---|
| DMOZ (LSHTC2, дерево) | 27 875 | 394 756 / 104 263 | 1.0239 | 5 | Table 10, p. 31 |
| DBpedia Small (LSHTC2, DAG) | 36 504 | 456 886 / 81 262 | 1.8596 | 10 | Table 10, p. 31 |
| DBpedia Large (LSHTC3, DAG) | 325 056 | 2 365 436 / 452 167 | 3.2614 | 14 | Table 10, p. 31 |
**max_L:** 325 056 (Table 10, p. 31, DBpedia Large, «#cats»; L_unit — категорії, у які класифікують системи; для DBpedia Large системам дозволено і внутрішні вузли, p. 37). Train inst per cat: 14.16 / 12.5 / 7.2 (Table 10) — непряма ознака хвоста; частка міток <5 прикладів — не подано.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Кількість колекцій | 3 (DMOZ, DBpedia Small, DBpedia Large) | — | §4.1, Table 10, p. 31 |
| Кількість кейс-стаді | 6 (§3.1–3.6) + зведення Table 9 | — | pp. 22–29 |
| Ранги систем: плоска accuracy vs ієрархічні міри — різні; ієрархічні між собою — теж різні | якісно (Kendall τ, Tables 12/15/18/21/24/26) | DMOZ, DBpedia S/L | §4.3, pp. 32–39 |
| Міри у порівнянні | flat accuracy, GIE, MGIA, F_H (hF), l_Δ(Y_aug,Ŷ_aug), F_LCA (+ порогові варіанти max path 2/4) | — | Table 9, p. 29; Tables 20, 23, 25 |
Числових значень мір за системами не переносив (Tables 11–27 — рейтинги учасників LSHTC).

## 6. Що бере огляд
- **§12 / T12 (головне джерело):** уніфікація {pair-based ↔ мінімальний потік; set-based ↔ доповнення множин + перетин/симетрична різниця}; припущення кожної міри — Table 9: GIE (tree/DAG, single-label pairing), MGIA (tree/DAG, multi-label), F_H (Kiritchenko; tree/DAG, multi-label, над-штрафує глибокі вузли, не бачить alternative paths), l_Δ (Cesa-Bianchi; те саме), F_LCA (tree/DAG, multi-label, alternative paths ✔). metric_sees для всіх = tree-distance (відстань/спільні предки), рідкісність — НІ; тавтологія: set-based міри з розширенням предками винагороджують top-down/ancestor-consistent методи; LCA частково знімає це (доповнює лише до LCA); емпірично — вибір міри змінює ранжування систем (§4.3) ⇒ аргумент для T12 і §13 (нейтральність метрики).
- **§3.3 / §9 (хвіст):** Table 10 — «train inst per cat» 7.2 для DBpedia Large: масштаб 3·10⁵ категорій з ~7 прикладами на категорію — довгий хвіст як факт колекції, але жодна міра його не враховує ⇒ прогалина «metric_sees rarity» відкрита до PSP@k (Jain 2016).
- **§11 / T10:** LSHTC2/3 колекції з глибиною 5/10/14 та multi-label factor; DBpedia Large = «Wiki-325K»-масштаб (325 056 категорій) — місток між HTC-метриками і XMC-бенчмарками.
- **§4 / T4:** як огляд метрик — охоплює ієрархію ✔ (tree+DAG), масштаб ✔ (до 3.3·10⁵ категорій, LSHTC), хвіст ✘ (лише статистика Table 10), модальність ✘ (текст). Кількісні таблиці ✔ (Tables 11–27, Kendall τ).
- **§8.1:** термінологічно — Over/under-specialization, alternative paths, pairing — словник для §8 і §12.

## 7. Цитати ≤15 слів
- «ill-equipped to address large scale problems with hundreds of thousands of hierarchically related classes» (§1, p. 2)
- «Adding all the ancestors has the undesirable effect of over-penalizing errors» (§2.4.2, p. 15)
- «In multi-label classification GIE's concept of "best" matching fails to address» (§2.3.2, p. 13)
- «the rankings also differ between hierarchical measures» (§4.3, p. 32)
- «one should choose the LCA measures over MGIA, due to the multiple counting of paths» (§3.7, p. 29)

## 8. Розбіжності, застереження, зв'язки
- Індекс: max_L=null → з тексту 325 056 (Table 10, p. 31). Індексна нотатка «metric_sees=tree-distance… рідкісність не бачить» — підтверджена для всіх шести мір.
- Індекс каже «An arXiv preprint… believed to exist but was not verified» — текст, який я читав, і є arXiv:1306.6802v2 (1 Jul 2013); нумерація сторінок — за препринтом (1–40), не за DMKD (820–865).
- Рік: Crossref issued 2014 (online), том 29(3) — 2015; цитувати 2015.
- Індексний абстракт згадує «pair-based and set-based families» — точно; але новизна — ДВІ міри (MGIA і LCA-F), не лише LCA.
- Cesa-Bianchi 2006 у Kosmopoulos класифіковано як set-based з відсіканням (eq. 4–5, p. 14) — тобто H-loss = l_Δ на модифікованих множинах; це узгоджує cesabianchi2006incremental з set-based сімейством.
- Silla 2011 (p. 27) стверджує, що hP/hR/hF придатні «to any hierarchical classification scenario»; Kosmopoulos показує їхні патології (над-штраф глибоких вузлів, alternative paths) — розбіжність оглядів, фіксувати в T12.
- Зв'язки: kiritchenko2006learning (F_H), cesabianchi2006incremental (l_Δ з відсіканням), costa2007review (попередній огляд, single-label), silla2011survey, partalas2015lshtc (LSHTC-колекції), dekel2004large (tree-induced error), jain2016extreme (PSP — доповнення осі рідкісності).
