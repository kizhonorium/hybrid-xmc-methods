# huang2021balancing — Balancing Methods for Multi-label Text Classification with Long-Tailed Class Distribution (FL / CB / R-FL / NTR / DB / CB-NTR над BERT, до 18 211 MeSH-міток)

**Бібл.:** Huang Y., Giledereli B., Köksal A., Özgür A., Ozkirimli E. Balancing Methods for Multi-label Text Classification with Long-Tailed Class Distribution. EMNLP 2021, pp. 8153–8161. DOI: 10.18653/v1/2021.emnlp-main.643; arXiv: 2109.04712 (v2) · статус: verified (Crossref)
**Повний текст:** прочитано повністю (arXiv v2, 10 с.: анотація, §1–5, Табл. 1–2, Appendix A; адреси — сторінки arXiv-версії)

## 1. Проблема, яку розв'язує
У мультимітковому тексті два переплетені дефекти: довгий хвіст (class imbalance) і **зчеплення міток** (label linkage / co-occurrence): «Re-sampling and re-weighting … result in oversampling of common labels» (Abstract, p. 1), бо приклад із хвостовою міткою зазвичай несе й головні. Приклад: nickel (8) майже завжди з acq (1650) чи copper (47) (Fig. 1, p. 1). Мета — перенести з зорового long-tail (Lin 2017, Cui 2019, Wu 2020) балансувальні втрати в NLP і перевірити на малій (Reuters-21578, 90 міток) та великій (PubMed/MeSH, 18 211 міток) колекціях.

## 2. Метод
Усі втрати — per-label модифікації BCE над BERT-логітами z_i^k, p_i^k = σ(z_i^k) (§2, p. 2). (1) **FL**: −(1−p)^γ log p для позитивів, −p^γ log(1−p) для негативів (eq. 2, p. 3). (2) **CB** (Cui 2019): множник r_CB = (1−β)/(1−β^{n_i}) на «ефективну кількість» прикладів мітки i (eq. 3–4, p. 3). (3) **R-FL** (перебалансування з Wu 2020): у single-label ймовірність ресемплінгу P_i^C = (1/C)(1/n_i); у мультимітці приклад з кількома мітками пересемплюється з P^I = (1/C)Σ_{y_k=1} 1/n_i, тож вага r_DB = P_i^C / P^I і згладжена r̂_DB = α + σ(β(r_DB − μ)) ∈ [α, α+1] (eq. 5, p. 3) — **єдиний компонент, що явно враховує спів-входження**. (4) **NTR** (negative-tolerant regularization): q_i^k = σ(z_i^k − v_i) для позитивів і σ(λ(z_i^k − v_i)) для негативів з масштабом 1/λ на негативний член; клас-специфічний зсув v_i = −κ·b̂_i, b̂_i = −log(1/p_i − 1), p_i = n_i/N (eq. 6–7, p. 3) — «lower the threshold for tail classes and to avoid over-suppression» (p. 3). (5) **DB** = r̂_DB × NTR × focal (eq. 8, p. 3). Новий варіант **CB-NTR** = r_CB замість r̂_DB (§4, p. 5). Енкодер: bert-base-cased (Reuters) / biobert-base-cased-v1.1 (PubMed), BertForSequenceClassification, AdamW (Appendix A, p. 8). Бейзлайн — SVM one-vs-rest. Структура міток не використовується (MeSH — ієрархічна номенклатура, але ієрархія ніде не задіяна).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | reweighting | text | stated (P, G, M, W) / inferred (R) |
- **P=none** — плоский BERT-класифікатор з 18 211 сигмоїдними виходами; простір міток не розбивається.
- **G=none** — таксономія не використовується, хоча мітки PubMed — MeSH-рубрики (§3.1, p. 3), які мають дерево; **структура міток не використовується** — типовий приклад «невикористаної заданої таксономії» для §9.
- **R=0** — жодної структурної ролі у навчанні/виводі.
- **W=reweighting** — усі досліджені механізми — множники у per-label BCE (r_CB за ефективною кількістю; r̂_DB за спів-входженням; 1/λ і зсув v_i для негативів; focal-модуляція); «the main idea of these balancing methods is to reweight BCE» (§2, p. 2).
- **M=text** — новини Reuters, біомедичні анотації PubMed (Table 1, p. 3).

## 4. Датасети й масштаб
| Колекція | L | N (docs) | Сер. міток/док | Сер. док/мітку | Split | Джерело |
|---|---|---|---|---|---|---|
| Reuters-21578 | 90 | 10 788 | 1.24 | 148.11 | 7 769 train (1 000 val) / 3 019 test | Table 1, p. 3; §3.1, p. 3 |
| PubMed (BioASQ, MeSH, 2020–2021) | 18 211 | 224 897 | 12.30 | 151.88 | 10 000 на val+test | Table 1, p. 3; §3.1, p. 3 |
**max_L:** 18 211 (Table 1, p. 3; L_unit: плоскі MeSH-рубрики, лише ті, що зустрічаються). Хвіст: Reuters — head 30 (≥35), medium 31 (8–35), tail 30 (≤8 прикладів); PubMed — head 6 018 (≥50), medium 5 581 (15–50), tail 6 612 (≤15) (§3.1, p. 3–4) ⇒ **36.3 % міток PubMed мають ≤15 прикладів** (6612/18211, обчислено).

## 5. Метрики та ключові числа (micro-F1 / macro-F1)
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Total: SVM / BCE / FL / CB / NTR-FL / CB-NTR / DB | 87.60/51.63 · 89.14/47.32 · 89.97/56.83 · 89.23/52.96 · 90.70/60.70 · 90.74/63.31 · 90.62/64.47 | Reuters | Table 2, p. 4 |
| Tail(≤8): BCE / FL / CB / R-FL / NTR-FL / CB-NTR / DB | 0.00/0.00 · 27.40/15.37 · 23.08/9.93 · 25.00/14.22 · 39.51/22.33 · 46.32/32.31 · 48.89/31.39 | Reuters | Table 2, p. 4 |
| Total: SVM / BCE / FL / CB / NTR-FL / CB-NTR / DB | 58.54/13.31 · 26.17/0.02 · 58.30/13.94 · 58.57/13.67 · 60.92/16.99 · 61.07/18.40 · 60.63/19.19 | PubMed | Table 2, p. 4 |
| Medium(15–50): FL / CB / NTR-FL / CB-NTR / DB | 26.39/8.15 · 24.50/7.39 · 33.14/11.39 · 37.18/13.43 · 41.14/15.33 | PubMed | Table 2, p. 4 |
| Tail(≤15): SVM / BCE / FL / CB / NTR-FL / CB-NTR / DB | 6.94/0.67 · 0.00/0.00 · 8.58/0.86 · 9.92/1.01 · 15.86/1.82 · 24.15/2.97 · 24.19/3.08 | PubMed | Table 2, p. 4 |
| Приріст tail micro-F1 DB над FL / CB | +21.49 / +25.81 | Reuters | §4, p. 4 |
Спостереження: (i) чистий BCE на PubMed колапсує (26.17/0.02) — «dominance of head classes or negative instances» (§2, p. 2); (ii) CB (лише ефективна кількість) на PubMed майже не допомагає хвосту (9.92 vs FL 8.58); (iii) NTR — найбільший окремий внесок (NTR-FL 15.86); (iv) DB ≈ CB-NTR на хвості PubMed (24.19 vs 24.15), тобто перевага r̂_DB над r_CB видима на medium (41.14 vs 37.18), а не на tail.

## 6. Що бере огляд
- §9 (механізми хвоста в мультимітці): точні формули FL/CB/R-FL/NTR/DB для мультиміткового випадку (eq. 2–8, p. 3) і абляція (Table 2): у мультимітці головний ефект дає **толерантність до негативів** (NTR), а не перезважування за частотою; перезважування за спів-входженням (r̂_DB) допомагає середнім міткам; чистий CB майже нейтральний. Це те, що переноситься в XMC (кожна мітка — бінарна задача з величезною часткою негативів).
- §3.3: емпірика хвоста — 36.3 % MeSH-міток ≤15 прикладів; колапс BCE до нуля на хвості; micro-F1 ≈ 90 vs macro-F1 ≈ 50–60 як діагностика хвоста (§4, p. 4).
- §8.6 / §13 (невикористана таксономія): MeSH має дерево, але робота його ігнорує — приклад, де given-taxonomy доступна, а механізм — чисто частотний; питання для огляду: чи дасть ієрархічна регуляризація/розбиття додатковий приріст над DB на хвості.
- §10 (модальність): перенос механізмів із зображень (VOC/COCO-MLT, wu2020distribution) у текст без змін — аргумент модальної інваріантності W-механізмів.
- §12 / T12: head/medium/tail-розбиття за частотою (пороги 35/8 та 50/15) + micro/macro-F1 замість P@k — інший протокол, ніж у XMC-репозиторії; для T12 фіксувати пороги.
- T6: ⟨none, none, 0, reweighting, text⟩; hybrid=false; 18 211 міток — нижня межа «екстремального» режиму.

## 7. Цитати ≤15 слів
- «they result in oversampling of common labels» (Abstract, p. 1)
- «the main idea of these balancing methods is to reweight BCE» (§2, p. 2)
- «lower the threshold for tail classes and to avoid over-suppression» (§2.3, p. 3)
- «manually labelled for Medical Subject Headings (MeSH)» (§3.1, p. 3)
- «DB provides the biggest improvement in tail class assignment» (§4, p. 4)
- «It does not require additional information» (§5, p. 5)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, none, 0, reweighting (DB), text⟩ — без конфлікту. Індексна примітка «чи є 18 211 міток MeSH — не сказано в анотації» — текст підтверджує: MeSH-рубрики з BioASQ (§3.1, p. 3); ієрархія MeSH **не використовується**.
- Table 2 містить лише найкращі micro-/macro-F1 за порогом (§3.2, p. 4: «we evaluate its best micro-F1 and macro-F1 scores») — оптимізація порогу на тесті чи валідації не уточнена в основному тексті; числа не порівнянні з P@k-протоколом XMC.
- Пороги head/medium/tail різні для двох колекцій (35/8 vs 50/15) — «3-quantiles» за частотою; для T10 частка хвоста PubMed = 36.3 % за порогом ≤15 (не ≤5).
- Ablation: R-FL (лише перебалансування) на PubMed tail 11.45 vs NTR-FL 15.86 — NTR важливіший за r̂_DB; DB vs CB-NTR майже рівні на tail — «перевага DB» на хвості обмежена.
- Складність не обговорюється; вартість — та сама, що у BCE (множники), плюс один прохід для оцінки v_i.
- Код: https://github.com/Roche/BalancedLossNLP (Abstract, p. 1) → code_available=true.
- Зв'язки: cui2019classbalanced (CB), wu2020distribution (DB, NTR — джерело механізму), kang2020decoupling (альтернатива — перебалансування лише класифікатора), schultheis2024consistent (focal/asymmetric дають малий macro-приріст — узгоджено з малим ефектом FL тут), qaraei2021convex (propensity-ваги — інший важіль).
