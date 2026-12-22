# zhou2020hiagm — HiAGM: Hierarchy-Aware Global Model (структурний енкодер Tree-LSTM/GCN з апріорними ймовірностями залежностей + рекурсивна регуляризація)

**Бібл.:** Zhou J., Ma C., Long D., Xu G., Ding N., Zhang H., Xie P., Liu G. Hierarchy-Aware Global Model for Hierarchical Text Classification. ACL 2020, pp. 1106–1117. DOI: 10.18653/v1/2020.acl-main.104 · статус: verified (Crossref). arXiv-версії немає.
**Повний текст:** прочитано повністю (pdftotext -layout; сторінки — друковані ACL 1106–1117).

## 1. Проблема, яку розв'язує
Локальні (top-down) HTC-моделі мають багато параметрів і «exposure bias» через брак цілісної структурної інформації; глобальні моделі (recursive regularization Gopal & Yang 2013, RL HiLAP Mao 2019, meta-learning Wu 2019) використовують ієрархію «in a shallow manner» — «There is so far no global method that encodes the holistic label structure» (§1, p. 1106). Мета — кодувати цілу ієрархію як граф і дати тексту й міткам взаємодіяти (Abstract, p. 1106); заявлено пом'якшення «exposure bias and imbalanced data» (§1, p. 1107).

## 2. Метод
Ієрархія — орієнтований граф; ознака ребра (v_i → v_j) — апріорна ймовірність залежності з корпусу: P(U_j|U_i) = N_j/N_i (дитина за батьком; N_k — частота вузла у train), P(U_i|U_j) = 1.0, бо «the hierarchy ensures U_k given that v_child(k) occurs»; ймовірності дітей нормуються до 1 (eq. 1, §4.1, p. 1108). Структурний енкодер — двоспрямований Tree-LSTM або hierarchy-GCN зі зваженою матрицею суміжності з цих ймовірностей (top-down + bottom-up потоки, §4.2, p. 1109). Два варіанти злиття: **HiAGM-LA** (індуктивний) — мітки отримують ієрархічно-обізнані вбудовування через енкодер, далі multi-label attention над текстовими ознаками; **HiAGM-TP** (дедуктивний) — текстові ознаки S ∈ R^{n×d_c} лінійно проєктуються у вузлові входи V ∈ R^{C×d_v} і пропускаються через енкодер ієрархії; енкодер працює і на навчанні, і на виводі (§4.3, pp. 1110–1111). Класифікація: «We flatten the hierarchy by taking all nodes as leaf nodes for multi-label classification» → FC-шар; втрата L_m = L_c + λ·L_r, де L_c — BCE по всіх C вузлах, L_r = Σ_{i∈C}Σ_{j∈child(i)} ½‖w_i − w_j‖² — рекурсивна регуляризація Gopal & Yang 2013 на параметрах фінального FC (§4.4, p. 1111). Текстовий енкодер — bi-GRU (64) + 3 паралельні CNN {2,3,4}, GloVe-300, словник 60 K; Adam, батч 64, lr 1e-4 (Implementation Details, p. 1111). Гібридизації в сенсі рубрики немає (один нейронний енкодер + графовий енкодер міток; без індексу/дерева як компонента пошуку).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | text | stated (G, R, M) / inferred (P, W) |
- **P=none** — усі C вузлів оцінюються плоским BCE над повним простором (§4.4, p. 1111); жодного звуження кандидатів.
- **G=given-taxonomy** — «predefined hierarchy» RCV1/WOS/NYT (§4.1, p. 1108); ваги ребер оцінюються з корпусу (N_j/N_i), але ребра — з заданої таксономії.
- **R=3** — явний структурно-зважений доданок λ·L_r по ребрах батько–дитина у фінальній втраті (§4.4, p. 1111). Застереження: головний механізм — не втрата, а **архітектурний пріор** (структурний енкодер із апріорними ймовірностями), для якого в рубриці окремого коду немає; абляція «GCN w/o Rec» дає 83.95/63.23 проти 83.96/63.35 із L_r — «the recursive regularization is complementary but not necessary» (§5.2, Table 2, p. 1112). Індекс теж позначив R=3 як «coarse fit» — залишаю R=3 із цим прапорцем для кодувального проходу.
- **W=none** — жодного перезважування; заявлений ефект на «imbalanced data» і «low-frequency labels» (§1, p. 1107; §7, p. 1114) досягається через структурний енкодер і вимірюється Macro-F1 та порівневим Micro-F1 (Fig. 5, p. 1114).
- **M=text** — RCV1-V2, WOS, NYT (Table 1, p. 1111).

## 4. Датасети й масштаб
| Колекція | |L| | Глибина | Avg міток/зразок | Train / Val / Test | Джерело |
|---|---|---|---|---|---|
| RCV1-V2 | 103 | 4 | 3.24 | 20 833 / 2 316 / 781 265 | Table 1, p. 1111 |
| WOS (single-path) | 141 | 2 | 2.0 | 30 070 / 7 518 / 9 397 | Table 1, p. 1111 |
| NYT (multi-path) | 166 | 8 | 7.6 | 23 345 / 5 834 / 7 292 | Table 1, p. 1111 |
Зразки без міток або лише з однією міткою першого рівня вилучено з NYT (§5.1, p. 1111). RCV1-V2-R — версія з переставленими train/test (Table 4, p. 1113).
**max_L:** 166 (Table 1, p. 1111; NYT). L_unit: all-nodes — усі вузли (внутрішні й листкові) трактуються як класи (§4.4, p. 1111).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Micro-F1 / Macro-F1, HiAGM-TP (GCN) — найкраща | 83.96 / 63.35 | RCV1-V2 | Table 2, p. 1112 |
| Micro-F1 / Macro-F1, HiAGM-LA (TreeLSTM) | 82.54 / 61.90 | RCV1-V2 | Table 2, p. 1112 |
| Micro-F1 / Macro-F1, HiAGM-TP (GCN) w/o Rec | 83.95 / 63.23 | RCV1-V2 | Table 2, p. 1112 |
| HiLAP-RL (Mao 2019) / HMCN / TextRCNN | 83.30 / 60.10 · 80.80 / 54.60 · 81.57 / 59.25 | RCV1-V2 | Table 2, p. 1112 |
| Приріст над SOTA (Macro-F1 / Micro-F1) | +3.25 % / +0.66 % | RCV1-V2 | §1, p. 1107 |
| Micro-F1 / Macro-F1, HiAGM-TP (GCN) (TextRCNN 83.55 / 76.99) | 85.82 / 80.28 | WOS | Table 4, p. 1113 |
| Micro-F1 / Macro-F1, HiAGM-TP (GCN) (TextRCNN 70.83 / 56.18) | 74.97 / 60.83 | NYT | Table 4, p. 1113 |
| Micro-F1 / Macro-F1, HiAGM-TP (TreeLSTM) | 88.86 / 74.16 | RCV1-V2-R | Table 4, p. 1113 |
| Відносний час виводу за епоху: LA-TreeLSTM / LA-GCN / TP-TreeLSTM / TP-GCN | 1.0× / 0.9× / 3.2× / 1.1× | RCV1-V2 | Table 3, p. 1112 |
| Абляція: пропагація між УСІМА вузлами (без обмеження ієрархії) | 83.33 / 62.86 (vs 83.96 / 63.35) | RCV1-V2 | Table 5, p. 1114 |
| Порівневий Micro-F1 (NYT): краще за базу «на всіх рівнях, особливо глибоких» | лише графік | NYT | Fig. 5, p. 1114 |

## 6. Що бере огляд
- §8.2 (межа масштабу HTC): визначальна робота «глобального» покоління — L ∈ {103, 141, 166}, глибина 2–8, N_train 20–30 K (Table 1, p. 1111); GCN над усіма C вузлами й проєкція тексту у C×d_v (HiAGM-TP) — пам'ять/час O(C) на зразок, що й пояснює, чому цей клас не виходить за 10^2–10^3 міток. Вартість повідомлено лише як відносний час виводу (Table 3, p. 1112); абсолютного часу й пам'яті GPU немає.
- §7.4 / T6: ⟨none, given-taxonomy, 3, none, text⟩; hybrid=false; partition_pipeline=false; uses_tree_distance=false (ребра батько–дитина й N_j/N_i, не d_T).
- §8.1 (ролі): третій спосіб використання ієрархії — як **архітектурний пріор представлення** (структурний енкодер) — не покривається R=1/2/3/4 рубрики; HiAGM — головний приклад цієї прогалини (див. §8).
- §8.4 / T8: явний доданок L_r (джерело штрафу — евклідова відстань параметрів батька й дитини; d_T — ні; n_l — ні, хоча ваги ребер N_j/N_i частотно-залежні; multi-label; max L = 166; partition-конвеєр — ні; текст; метрика приросту — Macro-F1/Micro-F1); внесок L_r ≈ 0.1 п.п. (Table 2, p. 1112) — аргумент, що на 10^2 міток регуляризатор Gopal майже не дає ефекту поверх енкодера.
- §8.6 (імпліцитна): апріорні ймовірності з корпусу — гібрид заданої структури (ребра) й навчених ваг; абляція Table 5 (p. 1114) показує, що зняття обмеження ієрархії (пропагація між усіма вузлами) шкодить.
- §9 (хвіст): заявка «especially on the low-frequency labels» (§7, p. 1114) підкріплена лише Macro-F1 і порівневим Micro-F1 (Fig. 5) — без розбиття за частотою міток.
- §11 / T10: RCV1-V2 (103, глибина 4), WOS (141, 2), NYT (166, 8) з розбиттями; глибина — з Table 1, p. 1111; частка міток <5 прикладів — не повідомлена.
- §12 / T12: Micro-F1/Macro-F1 «standard evaluation metrics (Gopal and Yang, 2013)»; значущість p<0.01 проти TextRCNN (Table 2, p. 1112).
- §5 (еволюція): точка 2020 — перехід HTC від top-down/RL до графових енкодерів ієрархії; наступники HiMatch (2021), HiTIN (2023).

## 7. Цитати ≤15 слів
- «There is so far no global method that encodes the holistic label structure» (§1, p. 1106)
- «Note that the hierarchy ensures U_k given that v_child(k) occurs» (§4.1, p. 1108)
- «We flatten the hierarchy by taking all nodes as leaf nodes for multi-label classification» (§4.4, p. 1111)
- «the recursive regularization is complementary but not necessary with our proposed architecture» (§5.2, p. 1112)
- «a better performance than the baseline on all levels, especially among deep levels» (§5.4, p. 1114)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy, 3, none, text⟩ і max_L=166 підтверджені (Table 1, p. 1111). Індекс сам позначив R=3 як «coarse fit»: у тексті явний доданок L_r є (§4.4), тож R=3 буквально виконується, але це не головний механізм — головний є архітектурним (структурний енкодер + апріорні ймовірності), і абляція показує, що L_r майже нічого не додає. Пропоную кодувальному проходу або зафіксувати R=3 з приміткою «architectural prior», або розширити рубрику.
- L_unit = all-nodes (§4.4): RCV1 = 103 тут vs 137 у Gopal & Yang 2013 (листки після породження) — та сама колекція, різні одиниці; для T10/T13 указати обидва.
- Часова вартість — лише відносна (Table 3); жодних абсолютних годин/ГБ; HiAGM-TP з Tree-LSTM у 3.2× повільніший за LA.
- Код і розбиття WOS/NYT: https://github.com/Alibaba-NLP/HiAGM (§1, p. 1107) → code_available=true.
- Зв'язки: L_r — прямий спадкоємець gopal2013recursive; HiLAP (mao2019hilap) — найсильніший попередник у Table 2; HiMatch (chen2021himatch) і HiTIN (zhu2023hitin) будують поверх HiAGM (структурний енкодер, ті самі три колекції).
