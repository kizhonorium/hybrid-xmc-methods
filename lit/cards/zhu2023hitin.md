# zhu2023hitin — HiTIN: Hierarchy-aware Tree Isomorphism Network (кодувальне дерево за структурною ентропією + легкий GIN-подібний енкодер)

**Бібл.:** Zhu H., Zhang C., Huang J., Wu J., Xu K. HiTIN: Hierarchy-aware Tree Isomorphism Network for Hierarchical Text Classification. ACL 2023, pp. 7809–7821. DOI: 10.18653/v1/2023.acl-long.432 · arXiv: 2305.15182 (v2) · статус: verified (Crossref + arXiv).
**Повний текст:** прочитано повністю (pdftotext -layout арXiv v2; у файлі немає розривів сторінок — адреси за секціями/таблицями/рівняннями; Fig. 1 з кількістю параметрів у тексті нечитабельна).

## 1. Проблема, яку розв'язує
Dual-encoder HTC (HiAGM, HTCInfoMax, HiMatch) «achieve weak performance gains with huge memory overheads and their structure encoders heavily rely on domain knowledge» — апріорні ймовірності міток і семантика назв міток (Abstract). Мета — «memory-friendly» модель, що використовує «only syntactic information of the label hierarchy» без статистик корпусу й семантики міток (Abstract; §1).

## 2. Метод
Текстовий енкодер — TextRCNN (GloVe) або BERT (§4.1). Представлення документа дублюється й проєктується у |Y| вузлових вбудовувань листків (навчувані ваги, зсув B_H ∈ R^{|Y|×d_v}; eq. 7–8, §4.2). Ієрархію міток G_L перетворює **CIRCA** (CodIng tRee Construction Algorithm) на кодувальне дерево T_L фіксованої висоти K, мінімізуючи K-вимірну структурну ентропію (Li & Pan 2016): Stage 1 — злиття пар вузлів у повне бінарне дерево з пріоритетом найбільшого зменшення ентропії; Stage 2 — стискання до висоти K вилученням внутрішніх вузлів з мінімальним приростом ентропії; Stage 3 — вирівнювання висоти листків (Algorithm 1, §4.2; Appendix A). Листки T_L — усі мітки (V⁰ = V_{G_L}), кожен внутрішній вузол — розбиття своїх дітей, корінь — уся множина міток (§4.2). Вбудовування внутрішніх вузлів обчислюються знизу вгору GIN-подібним чином: x_v^i = MLP^i(Σ_{n∈C(v)} x_n^{i−1}) (eq. 10); підсумкове H_T = Concat(Pool({x_v^i}) | i ∈ [0,K]) (eq. 11); класифікатор P = Sigmoid(H_T·W_c + b_c) (eq. 12, §4.3). Втрата L = L_C (BCE) + λ·L_R, де L_R — рекурсивна регуляризація Gopal & Yang 2013 над вагами суміжних класів W_c (eq. 13–15, §4.3). K=2 для всіх колекцій; d_V = 512 (RCV1) / 300 (WOS, NYT); Pool = сума (TextRCNN) / середнє (BERT); BERT: d=768, batch 12, lr 2e-5 (Implementation Details, §5.1). Гібридизації в сенсі рубрики немає (нейронний енкодер + структурний енкодер без індексу пошуку).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | text | stated (G, W, M) / inferred (P, R) |
- **P=none** — фінальний сигмоїдний класифікатор плоский над усім |Y| (eq. 12, §4.3); кодувальне дерево — структура агрегації представлень, не звуження кандидатів. Примітка для T9: CIRCA все ж будує **диз'юнктне ієрархічне розбиття міток** (висота K) із заданої таксономії — див. §6.
- **G=given-taxonomy** — вхід CIRCA — задана ієрархія міток G_L (eq. 9, §4.2); кодувальне дерево — похідна («learned» вторинно), без корпусних статистик і семантики міток (Abstract).
- **R=3** — явний доданок λ·L_R (рекурсивна регуляризація по суміжних класах, eq. 14–15, §4.3); абляція «w/o LR» знижує Macro-F1 на 0.63 / 1.25 / 1.14 (WOS / RCV1-v2 / NYT; Table 4, §5.3). Головний механізм — архітектурний пріор (кодувальне дерево як структура message passing), для якого в рубриці окремого коду немає — та сама прогалина, що й у HiAGM; індекс позначив R=3 як «provisional».
- **W=none** — «without prior statistics or label semantics» (Abstract); заява «CIRCA could retain the information of low-frequency labels» (§5.3) без будь-якого перезважування чи розбиття за частотою.
- **M=text** — WOS, RCV1-v2, NYTimes (Table 1, §5.1).

## 4. Датасети й масштаб
| Колекція | |Y| | Avg міток | Глибина | Train / Dev / Test | Джерело |
|---|---|---|---|---|---|
| WOS | 141 | 2.0 | 2 | 30 070 / 7 518 / 9 397 | Table 1, §5.1 |
| RCV1-v2 | 103 | 3.24 | 4 | 20 833 / 2 316 / 781 265 | Table 1, §5.1 |
| NYTimes | 166 | 7.6 | 8 | 23 345 / 5 834 / 7 292 | Table 1, §5.1 |
Розбиття й препроцесинг — за Zhou et al. 2020 (§5.1).
**max_L:** 166 (Table 1, §5.1; NYTimes). L_unit: all-nodes (усі вузли ієрархії — листки кодувального дерева, §4.2; як у HiAGM).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Micro-F1 / Macro-F1, HiTIN (TextRCNN) (HiAGM 85.82 / 80.28; HiMatch 86.20 / 80.53) | 86.66 / 81.11 | WOS | Table 2, §5.2 |
| Micro-F1 / Macro-F1, HiTIN (TextRCNN) (HiAGM 83.96 / 63.35; HiMatch 84.73 / 64.11) | 84.81 / 64.37 | RCV1-v2 | Table 2, §5.2 |
| Micro-F1 / Macro-F1, HiTIN (TextRCNN) (HiAGM 74.97 / 60.83) | 75.13 / 61.09 | NYTimes | Table 2, §5.2 |
| Середній приріст над TextRCNN (Micro / Macro) | +3.55 % / +4.72 % | 3 колекції | §5.2 |
| Micro-F1 / Macro-F1, HiTIN (BERT) (HGCLR 87.11 / 81.20) | 87.19 / 81.57 | WOS | Table 3, §5.2 |
| Micro-F1 / Macro-F1, HiTIN (BERT) (HGCLR 86.49 / 68.31; BERT+HiMatch 86.33 / 68.66) | 86.71 / 69.95 | RCV1-v2 | Table 3, §5.2 |
| Micro-F1 / Macro-F1, HiTIN (BERT) (HGCLR 78.86 / 67.96; BERT 78.24 / 65.62) | 79.65 / 69.31 | NYTimes | Table 3, §5.2 |
| Середній приріст над BERT (Micro / Macro); над HGCLR (Macro) | +1.2 % / +3.1 %; +1.12 % | 3 колекції | §5.2 |
| Абляція HiTIN(Random) — випадкове кодувальне дерево, Macro-F1 | 77.90 / 61.46 / 58.26 (повна 81.11 / 64.37 / 61.09) | WOS / RCV1-v2 / NYT | Table 4, §5.3 |
| Абляція w/o L_R, Macro-F1 | 80.48 / 63.12 / 59.95 | WOS / RCV1-v2 / NYT | Table 4, §5.3 |
| Оптимальна висота K; при зростанні K якість «severely degraded» | K = 2 для всіх | усі | §5.4, Fig. 3 |
| Складність CIRCA | O(h_max(|E_G| log|V_G| + |V_G|)), h_max ≤ log|V_G| | — | Appendix A |
| Кількість параметрів vs Micro-F1 (WOS) | лише графік (нечитабельний у тексті) | WOS | Fig. 1, §1 |

## 6. Що бере огляд
- §8.2 (межа масштабу HTC): третя точка лінії HiAGM→HiMatch→HiTIN на тих самих L ∈ {103, 141, 166}; аргумент статті — пам'ять структурних енкодерів dual-encoder HTC («huge memory overheads», Abstract) — саме той бар'єр, що не дає цим моделям вийти на 10^4+. Вартість повідомлено лише як складність CIRCA (Appendix A) і графік параметрів (Fig. 1); абсолютних ГБ/годин немає.
- §7.4 / T6: ⟨none, given-taxonomy, 3, none, text⟩; hybrid=false; partition_pipeline=false; uses_tree_distance=false.
- §8.3 / §8.5 / T9 (як «схема розбиття без індексу»): CIRCA — диз'юнктне ієрархічне розбиття міток фіксованої висоти K; джерело подібності — лише ребра заданої таксономії (без ознак/корпусу); враховує задану таксономію — так (вона і є входом); критерій балансу — мінімум структурної ентропії (Stage 1 бінарні злиття, Stage 2 стискання, Stage 3 вирівнювання листків); m = 1; вартість O(h_max(|E| log|V| + |V|)); вплив на хвіст — не вимірюваний, лише твердження про «low-frequency labels» (§5.3); max L = 166. Випадкове дерево замість CIRCA коштує 2.8–3.2 п.п. Macro-F1 (Table 4) — аналог аргументу Parabel «навчене дерево vs випадкове».
- §8.4 / T8: явний доданок L_R (батько–дитина, евклідова відстань ваг класифікатора); d_T — ні; n_l — ні; multi-label; max L = 166; partition-конвеєр — ні; текст; приріст L_R — 0.6–1.3 Macro-F1 (Table 4).
- §8.6 (імпліцитна): «only syntactic information of the label hierarchy» — ієрархія без семантики й статистик; контрапункт HiAGM (апріорні ймовірності) та HiMatch (семантика назв).
- §9 (хвіст): заява без вимірювання за кошиками; лише Macro-F1 і «3.69 % Macro-F1 on NYT, which has the deepest label hierarchy» (§5.2).
- §11 / T10: ті самі WOS/RCV1-v2/NYT (Table 1) — жодної нової колекції.
- §12 / T12: Micro-F1/Macro-F1 (§5.1).

## 7. Цитати ≤15 слів
- «weak performance gains with huge memory overheads» (Abstract)
- «with only syntactic information of the label hierarchy» (Abstract)
- «As K grows, the performance of HiTIN is severely degraded» (§5.4)
- «CIRCA could retain the information of low-frequency labels» (§5.3)
- «the text encoder is more important than other components» (Limitations)

## 8. Розбіжності, застереження, зв'язки
- **max_L:** індекс — null («hundreds of labels»); текст — 166 (Table 1) → заповнено.
- **R:** індекс «R=3 provisional (structure-encoder pattern; no explicit loss term)» — насправді явний доданок λ·L_R Є (eq. 14–15), тож R=3 буквально виконується; але головний механізм — кодувальне дерево як архітектурний пріор (та сама прогалина рубрики, що для HiAGM). Абляція показує, що L_R тут важливіший (до 1.25 Macro-F1), ніж у HiAGM (≈0.1).
- Кодувальне дерево — навчена (за ентропією) переструктуризація заданої таксономії: G=given-taxonomy первинно, «learned» вторинно; для T9 це «схема розбиття, що враховує задану таксономію», але без ролі індексу.
- Пам'ять — центральна теза статті, але єдине кількісне свідчення — Fig. 1 (нечитабельна в текстовій копії); у сайдкарі memory=«graph only».
- Limitations: без семантики міток модель залежить від текстового енкодера; з BERT прирости Micro-F1 «slight, especially on WOS».
- Код: https://github.com/Rooooyy/HiTIN (§1) → code_available=true.
- Зв'язки: будує на HiAGM (zhou2020hiagm) і порівнюється з HiMatch (chen2021himatch), HTCInfoMax, HGCLR; L_R — від gopal2013recursive.
