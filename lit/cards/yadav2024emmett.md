# yadav2024emmett — EMMETT / IRENE: екстремальна мета-класифікація — синтез OvA-класифікатора для нової (zero-shot) мітки з K найближчих класифікаторів спостережених міток (ANNS-селектор + transformer-генератор)

**Бібл.:** Yadav S., Saini D., Buvanesh A., Paliwal B., Dahiya K., Asokan S., Prabhu Y., Jiao J., Varma M. Extreme Meta-Classification for Large-Scale Zero-Shot Retrieval. KDD 2024 (Barcelona), 20 pp. DOI: 10.1145/3637528.3672046 · arXiv: 2606.25237 (v1, 23 Jun 2026 — постинг через ~2 роки після KDD; facts:r2-sweep-2024-2026) · статус: verified (publisher page + arXiv API)
**Повний текст:** прочитано повністю (§1–8, Tables 1–9, Appendix B, D); частина §4 (рядки з рисунками) у pdftotext не читається — деталі втрати генератора G відновлено з §5–6. Нумерація сторінок — за arXiv-версією (20 с.).

## 1. Проблема, яку розв'язує
Масштабний пошук, де «novel (zero-shot) items can arrive continuously at a rapid pace» (Abstract, p. 1). Siamese-двоенкодери дешево додають нові елементи, але «the small encoder lacks sufficient capacity for the necessary world knowledge» (Abstract); XC-моделі з окремим класифікатором на елемент точніші на спостережених, але «cannot be trained for novel items due to data and latency constraints» (Abstract). Теоретично: складність Радемахера OvA-класифікаторів росте лінійно з L — ℜ̂_S(F) ≤ LBW/√N (Lemma 4, §5, p. 7), тоді як складність генератора мета-класифікаторів O(B‖M‖² d ln(K+1)) «is independent of L» (Lemma 2, §5, p. 7). Це задача «нескінченного хвоста»: нові мітки мають 0 навчальних запитів.

## 2. Метод
EMMETT — каркас із двох модулів над фіксованим базовим XC (енкодер E + OvA-класифікатори W спостережених елементів): (1) Classifier Selector S — для нового елемента z_ℓ «retrieves K classifiers of related items using an ANNS index built on the item representations E(Z_s), served via approaches such as DiskANN» через MIPS argmax_K{z_ℓᵀz_o} (§4, p. 4; O(log L)); (2) Meta-classifier Generator G — transformer, на вхід «the selected classifiers and the novel item's encoder representation», через self-attention і лінійні блоки видає мета-класифікатор u (§4, p. 4). IRENE — конкретна реалізація: 6-шаровий DistilBERT, навчений NGAME/ANCE/MACLR/DPR; класифікатори W — OvA BCE як у Renée, але спільно навчається лише один вихідний transformer-шар; далі G навчається при K=3, D=1 шар (§6, p. 7). Вивід: генералізований zero-shot — пошук серед спостережених + нових класифікаторів через ANNS. DEXA (класифікатор на кластер елементів) автори називають «a naive version of EMMETT» (§2, p. 3). Proof-of-concept: GPT-4 як селектор S замість ANNS — +1 % P@1 за ×10⁴ часу (Table 9, p. 15). Гібридизація: нейронний двоенкодер + OvA-класифікатори + ANN-індекс (DiskANN) як названий компонент відбору + transformer-генератор.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| learned-index | learned | 1 | transfer | text | stated (P, M) / inferred (G, R, W) |
- **P=learned-index** — ANNS-індекс (DiskANN) над вбудовуваннями спостережених елементів-міток є названим модулем (S), що визначає, які K класифікаторів формують мета-класифікатор (§4, p. 4); партиціонування на кластери відсутнє (кластерний варіант — DEXA, §2, p. 3).
- **G=learned** — структура (граф сусідства) будується з даних, з енкодерних представлень елементів; жодна зовнішня таксономія не використовується — навіть LF-WikiHierarchy-550K («Taxonomy Completion», Table 1, p. 7) обробляється як плоский набір елементів. Прецедент кодування — jain2019slice (HNSW → G=learned); альтернатива G=none (mehta2024astra) — див. §8.
- **R=1** — індекс лише звужує до K=3 сусідніх класифікаторів, що подаються на вхід G; втрати (OvA BCE для W; мета-класифікаторна втрата для G, §5) структурно сліпі, факторизація мети не обмежується структурою. Підказка індексу R=0 — переглянуто, бо S працює і під час навчання G (§6, p. 7).
- **W=transfer** — механізм для міток без прикладів: перенесення/комбінування класифікаторів спостережених міток у класифікатор нової (мета-класифікація); частотне зважування, propensity, аугментація відсутні; текст мітки використовується лише через енкодер (не label-features у сенсі DECAF).
- **M=text** — короткі тексти (запити, назви товарів, ключові слова) і довгі (Wikipedia) (Table 1, p. 7).

## 4. Датасети й масштаб
| Колекція | Елементи (мітки): спостережені / нові | Запити: train / novel test / gen test | Тип | Джерело |
|---|---|---|---|---|
| KeywordPrediction-10M (приватний, Bing) | 4 999 996 / 5 435 443 | 220 845 427 / 5 022 052 / 5 022 052 | short-text, query→keyword | Table 7, p. 14 |
| LF-AOL-270K-10 | 245 543 / 27 282 | 3 689 542 / 68 491 / 519 352 | query completion | Table 7, p. 14 |
| LF-WikiHierarchy-550K-10 | 494 733 / 54 970 | 1 587 567 / 339 086 / 397 870 | taxonomy completion | Table 7, p. 14 |
| LF-AmazonTitles-1.3M-10 | 1 174 739 / 130 526 | 2 225 354 / 624 830 / 970 237 | product rec. | Table 7, p. 14 |
| LF-Wikipedia-500K-10 | 450 963 / 50 107 | 1 781 890 / 271 620 / 783 743 | category annotation, long-text | Table 7, p. 14 |
| 100M zero-shot keywords (продакшн) | ≈100 000 000 нових | вибірка запитів | sponsored search | Appendix D, p. 16; Table 10 |
Zero-shot спліт: випадкові s=10 % елементів → «novel» (§6, p. 7; Appendix B, p. 14). **max_L:** 100 000 000 (Appendix D, p. 16: «randomly sample 100 million advertiser keywords»; округлено, приватний; L_unit: елементи=мітки, лише нові). Найбільший точний: 10 435 439 (KeywordPrediction-10M, спостережені+нові, Table 7, p. 14); найбільший публічний: 1 305 265 (LF-AmazonTitles-1.3M-10). Глибина ієрархії — не застосовна; частка рідкісних — не подана (хвіст тут = 10 % міток із нулем запитів).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Zero-shot P@1 / R@10, NGAME → NGAME+IRENE | 30.90 / 54.20 → 36.47 / 59.57 | LF-AOL-270K-10 | Table 2, p. 8 |
| Zero-shot P@1 / R@10, NGAME → +IRENE | 46.01 / 58.66 → 69.29 / 80.40 | LF-WikiHierarchy-550K-10 | Table 2, p. 8 |
| Generalized P@1 / R@10, NGAME → +IRENE | 66.19 / 27.08 → 91.33 / 40.09 | LF-WikiHierarchy-550K-10 | Table 2, p. 8 |
| Zero-shot P@1 / R@10, NGAME → +IRENE | 30.42 / 36.44 → 31.56 / 38.83 | LF-AmazonTitles-1.3M-10 | Table 2, p. 8 |
| Zero-shot P@1 / R@10, NGAME → +IRENE | 46.96 / 65.27 → 44.91 / 67.79 (P@1 падає) | LF-Wikipedia-500K-10 | Table 2, p. 8 |
| Generalized P@1, NGAME → +IRENE | 81.86 → 78.99 (падає) | LF-Wikipedia-500K-10 | Table 2, p. 8 |
| Zero-shot P@1, MACLR → +IRENE | 30.37 → 69.45 | LF-WikiHierarchy-550K-10 | Table 2, p. 8 |
| Zero-shot P@1 / R@10, SemSup-XC; DEXA | 57.45 / 46.81; 54.83 / 66.89 | LF-WikiHierarchy-550K-10 | Table 2, p. 8 |
| Середній приріст IRENE, zero-shot: P@1 / R@10 | +10.1 / +11.9 п.п. | 4 колекції | Table 2 caption, p. 8 |
| Rep. time (ms/item): NGAME / DEXA / NGAME+IRENE; SemSup-XC retrieval | 0.08 / 0.48 / 0.54; 151.51 vs 0.43 | LF-AmazonTitles-1.3M-10 | Table 3, p. 8 |
| Навчання: енкодер NGAME / IRENE поверх | 83 h / 6 h (V100) | LF-AmazonTitles-1.3M-10 | §6, p. 8 |
| Абляція G: D=1,K=3 / Sum / wt. Sum, P@1 | 69.29 / 45.49 / 46.39; K=20: 69.07 | LF-WikiHierarchy-550K-10 | Table 4, p. 9 |
| Novel ratio 10 % → 40 %, generalized P@1: NGAME / +IRENE | 66.19→60.12 / 91.33→87.64 | LF-WikiHierarchy-550K | Table 5, p. 9 |
| One-shot P@1 / R@10: NGAME-retrained / IRENE-OneShot | 30.55 / 36.48 vs 31.92 / 39.72 | LF-AmazonTitles-1.3M-10 | Table 6, p. 9 |
| GPT-4-селектор vs ANNS: P@1 / R@10 / rep. time | 68.26 / 86.61 / 4000 ms vs 67.14 / 85.77 / 0.43 ms | підвибірка | Table 9, p. 15 |
| Онлайн A/B: CTR / quick-back; good-keyword (експерти) | +4.2 % / −0.9 %; +13 % | Bing sponsored search | §6, p. 8 |
| R@100 vs найкращий продакшн dense-ретривер | ≥ +4 % | 100M zero-shot keywords | Appendix D, p. 16 |
| Складність генератора / OvA-класифікаторів | O(B‖M‖² d ln(K+1)) (незалежно від L) / ≤ LBW/√N | — | Lemma 2, Lemma 4, §5, p. 7 |

## 6. Що бере огляд
- §7.6 (двоенкодери) / §7.5: гібрид «Siamese-енкодер + OvA-класифікатори + ANN-індекс + transformer-генератор» — синтез класифікатора за сусідами в просторі вбудовувань; ключова теза для §9: хвіст (0 прикладів) лікують ПЕРЕНЕСЕННЯМ за ембединговою близькістю, а не структурною відстанню таксономії — навіть на «Taxonomy Completion»-колекції ієрархію не використано.
- §7.1 / T6: ⟨learned-index, learned, 1, transfer, text⟩; hybrid=true; partition_pipeline=false; max L = 10⁸ (приватний) / 1.3M публічний.
- §7.8 / T7: складність генератора незалежна від L (Lemma 2) проти лінійної для OvA (Lemma 4); rep. time 0.54 ms; ANNS O(log L).
- §3.4 / §12: zero-shot vs generalized zero-shot протокол (P@k, R@k) — приклад оцінки «нескінченного хвоста» без PSP; T13: на LF-Wikipedia-500K-10 IRENE знижує P@1 (Table 2) попри підпис «consistently improves».
- §7.7: GPT-4 як селектор класифікаторів (Table 9) — LLM у ролі індексу, ×10⁴ дорожче за ANNS.
- §11 / T10: LF-AOL-270K, LF-WikiHierarchy-550K (Wikipedia-таксономія як ЗАДАЧА, не як структура методу), LF-AmazonTitles-1.3M, LF-Wikipedia-500K із zero-shot-splits (Table 7, p. 14).

## 7. Цитати ≤15 слів
- «the small encoder lacks sufficient capacity for the necessary world knowledge» (Abstract, p. 1)
- «efficiently synthesizes classifiers on-the-fly for novel items» (Abstract, p. 1)
- «retrieves K classifiers of related items using an ANNS index built on the item representations» (§4, p. 4)
- «Empirically, we found K ≈ 3 to work well» (§4, p. 4)
- «the complexity of the meta-classifier generator is independent of L» (§5, p. 7)
- «DEXA can be viewed as a naive version of EMMETT» (§2, p. 3)

## 8. Розбіжності, застереження, зв'язки
- Індекс: P=learned-index, G=none, R=0. Кодую G=learned (структура сусідства будується з даних, як у jain2019slice) і R=1 (індекс бере участь у навчанні G, шортлистячи K класифікаторів); R=0 неприйнятне, бо S — обов'язковий крок побудови входу G; альтернатива G=none за прецедентом mehta2024astra/dahiya2021siamesexml — на розсуд кодувального проходу.
- Табл. 2 підпис і §6 («consistently improves») суперечать рядку LF-Wikipedia-500K-10: NGAME+IRENE P@1 44.91 < 46.96 (zero-shot) і 78.99 < 81.86 (generalized).
- Назва колекції: Appendix B, p. 14 — «LF-WikiHierarchy-600K», таблиці — «550K»; сума 494 733 + 54 970 = 549 703.
- «Taxonomy Completion» (Table 1, p. 7) — тип задачі; ієрархія категорій Wikipedia не використовується ні в S, ні в G.
- max_L=10⁸ — округлене приватне число (Appendix D); для T6 подавати з приміткою; точний найбільший — 10 435 439 (Table 7).
- Рядки Table 10 (100M keywords) у текстовому витягу не збереглися — цитую лише текстову тезу «at least 4% superior … in R@100» (Appendix D, p. 16).
- arXiv-версія датована 2026-06-23 (через 2 роки після KDD 2024) — year=2024 за venue (facts:r2-sweep-2024-2026).
- Код: https://aka.ms/irene, проєкт https://aka.ms/emmett (p. 1, p. 3) → code_available=true.
- Зв'язки: Renée (OvA BCE, [20]), NGAME/DEXA (той самий колектив; DEXA = кластерний попередник), SemSup-XC/Zest-XML (zero-shot XC-бейзлайни), buvanesh2024enhancing (LEVER, спільні автори — інший механізм хвоста: дистиляція).
