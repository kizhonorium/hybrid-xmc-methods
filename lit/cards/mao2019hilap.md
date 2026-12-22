# mao2019hilap — HiLAP: Hierarchical Text Classification with Reinforced Label Assignment (політика обходу ієрархії як MDP; вивід — піддерево)

**Бібл.:** Mao Y., Tian J., Han J., Ren X. Hierarchical Text Classification with Reinforced Label Assignment. EMNLP-IJCNLP 2019, pp. 445–455. DOI: 10.18653/v1/D19-1042 · arXiv: 1908.10419 · статус: verified (arXiv + Crossref).
**Повний текст:** прочитано повністю (pdftotext -layout арXiv v1, 15 сторінок PDF з додатками; тут «p. k» = сторінка PDF, EMNLP-сторінка = 444 + k для k ≤ 11).

## 1. Проблема, яку розв'язує
Існуючі HTC-методи «either make local decisions regarding each label or completely ignore the hierarchy information during inference» — невідповідність між навчанням і виводом; плоский вивід дає неузгоджені передбачення (дитина без батька) або вимагає обов'язкового листка (Fig. 1, Abstract, p. 1). Ключові виклики — «large-scale, imbalanced, and structured label hierarchy» (§1, p. 1). Мета — навчити політику, що обходить ієрархію й вирішує, де розмістити об'єкт і коли зупинитись, однаково на навчанні й на виводі, з підтримкою multi-path і non-mandatory leaf (§2.1, p. 3).

## 2. Метод
HTC як MDP: об'єкт x_i починає в корені; дії на кроці t — обрати одну з невідвіданих дітей уже призначених міток або дію «стоп» (вбудовування e_stop), A_0 = C(l_0) — усі мітки рівня 1 (§2.1, p. 3). Стан s_t = ReLU(W1·ReLU(W2·[e_d; l_t])) — вбудовування об'єкта від базового енкодера (TextCNN / HAN / bow-CNN) конкатеноване з вбудовуванням поточної мітки; політика π(a|s;W) — сигмоїда/софтмакс над вбудовуваннями кандидатів C_t (§2.2, p. 4). Нагорода — Example-based F1 (EBF) призначених міток проти еталону з reward shaping: r_t = F1_t − F1_{t−1}; self-critical baseline: r̃_t = r_t − r̂_t, де r̂ — від жадібного декодування; policy gradient (Williams 1992) з дисконтом γ (§2.2, p. 4). **HiLAP-SL** — top-down supervised pre-training: на кожному кроці об'єкт спускається на рівень, BCE над дітьми C(l_t) (локальні per-parent ймовірності) — «works as if there were a set of local classifiers», хоча параметри спільні (§3.1, p. 4). **Плоский компонент** p_Flat = σ(W_Flat·e_d) з BCE по всіх мітках — регуляризатор базової моделі, на виводі не використовується (§3.2, p. 5); загальна ціль — O_RL + α·O_SL + O_f (§3.2, p. 5). Вивід — жадібний обхід; передбачення завжди валідне піддерево ієрархії, неузгодженість 0 % (Table 6, p. 8). Ефективність: e_d кешується й перевикористовується на всіх T кроках (§4.3, p. 6). Гібридизації в сенсі рубрики немає (нейронний енкодер + RL-політика; без індексу/дерева як компонента пошуку).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 4 | none | text | stated (G, R, M) / inferred (P, W) |
- **P=none** — простір міток не розбивається; обхід іде по заданій ієрархії, а плоский компонент оцінює всі L (§3.2, p. 5).
- **G=given-taxonomy** — RCV1/NYT (дерева), Yelp (DAG бізнес-категорій), FunCat (дерево), GO (DAG) (Table 1, p. 5).
- **R=4** — вивід сам є структурною сутністю: політика генерує шлях/піддерево ієрархії, «its predictions are always valid sub-trees of the label hierarchy» (§4.5, p. 8); навчання (нагорода EBF по траєкторії) і вивід використовують ієрархію однаково (Abstract, p. 1). Вторинно R=2: простір дій — лише діти вже призначених міток (жорстке top-down обмеження), а HiLAP-SL — per-parent BCE (§2.1, p. 3; §3.1, p. 4).
- **W=none** — жодного перезважування; приріст на непопулярних мітках — побічний ефект структурного виводу: «HiLAP is especially beneficial to those unpopular labels at the bottom levels» (§1, p. 2) за Fig. 5 (кошики P1/P2/P3 за кількістю прикладів, p. 8).
- **M=text** — три текстові колекції; FunCat/GO — нетекстові (білкові ознаки) «to test the generalization ability of HiLAP to non-textual data» (§4.1, p. 5) — метод ознако-агностичний, але «cross-modal» у сенсі рубрики немає.

## 4. Датасети й масштаб
| Колекція | Структура | |L| | Avg міток | Max міток | Train / Val / Test | Джерело |
|---|---|---|---|---|---|---|
| RCV1 | Tree | 103 | 3.24 | 17 | 23 149 / 2 315 / 781 265 | Table 1, p. 5 |
| NYT | Tree | 115 | 2.52 | 14 | 25 279 / 2 528 / 10 828 | Table 1, p. 5 |
| Yelp | DAG | 539 | 3.77 | 32 | 87 375 / 8 737 / 37 265 | Table 1, p. 5 |
| FunCat (білки) | Tree | 499 | 8.76 | 45 | 1 628 / 848 / 1 281 | Table 1, p. 5 |
| GO (білки) | DAG | 4 125 | 34.9 | 141 | 1 625 / 848 / 1 278 | Table 1, p. 5 |
Yelp: вилучено категорії з <100 бізнесами й бізнеси з <5 відгуками (Appendix A, p. 13). Найнижчі мітки об'єкта не обов'язково листки; кілька міток на рівень — «harder and more realistic than mandatory-leaf or single-path datasets such as IPC and LSHTC» (§4.1, p. 5). Глибина ієрархій не табульована (Fig. 5: рівні L1–L3 для NYT).
**max_L:** 4 125 (Table 1, p. 5; GO, DAG). L_unit: all-nodes — «|L| denotes the number of labels in the label hierarchy» (Table 1 caption, p. 5). Найбільша ТЕКСТОВА колекція — Yelp, 539.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Micro-F1 / Macro-F1 / EBF, HiLAP (bow-CNN) (HMCN 80.8 / 54.6 / 82.2; bow-CNN flat 82.7 / 44.7 / 83.3) | 83.3 / 60.1 / 85.0 | RCV1 | Table 2, p. 6 |
| TD-SVM (Liu et al. 2005) / SVM OvR / HSVM* / HR-SVM* (137 міток, непорівнянно) | 80.1 / 50.7 · 80.4 / 46.2 · 69.3 / 33.3 · 72.8 / 38.6 (Micro / Macro) | RCV1 | Table 2, p. 6 |
| Micro-F1 / Macro-F1 / EBF, HiLAP (bow-CNN) (HMCN 72.2 / 47.4 / 74.2; TD-SVM 73.7 / 43.7 / 75.0) | 74.6 / 51.6 / 76.6 | NYT | Table 3, p. 6 |
| Micro-F1 / Macro-F1 / EBF, HiLAP (HAN); HiLAP (bow-CNN) Macro-F1 (HMCN 42.7) | 69.7 / 38.1 / 72.4; 42.8 | Yelp | Table 3, p. 6 |
| Micro-F1 / Macro-F1 / EBF, HiLAP (HMCN 21.3 / 5.07 / 21.5; CLUS-HMC 25.2 / 4.14 / 24.1) | 26.5 / 7.50 / 27.4 | FunCat | Table 4, p. 7 |
| Micro-F1 / Macro-F1, HiLAP (HMCN 43.2 / 3.81; CLUS-HMC 41.4 / 3.01) | 45.4 / 5.87 | GO | Table 4, p. 7 |
| Приріст Macro-F1 над найкращою базою | +47.9 % / +53.9 % (відносно) | FunCat / GO | §4.4, p. 8 |
| Середній приріст Macro-F1 над базовими моделями; найкращий у 24 з 27 | +33.4 % | RCV1/NYT/Yelp × 3 бази | §4.4, p. 7 |
| Абляція (bow-CNN): Flat-Only / HiLAP-SL-NoFlat / HiLAP-SL / HiLAP-NoSL / HiLAP-NoFlat / HiLAP — Macro-F1 | 44.7 / 52.1 / 55.3 / 59.3 / 59.8 / 60.1 | RCV1 | Table 5, p. 8 |
| Неузгоджені передбачення: SVM / TextCNN / HMCN / HiLAP | 4.83 % / 3.74 % (29 186 з 781 265) / 3.84 % / 0 % | RCV1 | Table 6, p. 8 |
| HMCN Macro-F1 з деякими базами | < 10 (напр. 6.7 з TextCNN на Yelp) | Yelp | §4.4, p. 7; Fig. 4 |
| Вартість | не повідомлена (кешування e_d на T кроків; scutfbr-SVM = 927 навчань «infeasible») | — | §4.3, p. 6; Appendix B, p. 13 |

## 6. Що бере огляд
- §8.2 (межа масштабу HTC): текстові колекції 103–539 міток, N ≤ 87 K; GO з 4 125 вузлами — але 1 625 навчальних об'єктів і Macro-F1 ≈ 6, що показує, що «масштаб L» без N нічого не дає; вартість послідовного обходу не повідомлена.
- §8.6 / §8.1 (ролі) / T6: ⟨none, given-taxonomy, 4, none, text⟩ — ранній (до-LLM) взірець R=4 «вивід = траєкторія в ієрархії»; вторинно R=2 (діти як простір дій, HiLAP-SL per-parent). hybrid=false; partition_pipeline=false; uses_tree_distance=false.
- §7.4 / T7: базова модель довільна (TextCNN/HAN/bow-CNN); вартість — лише якісно (кешування e_d).
- §9 (хвіст): один із небагатьох HTC-звітів із кошиками популярності (P1/P2/P3 рівного розміру за #прикладів) і рівнями L1–L3 (Fig. 5, p. 8): «especially beneficial to unpopular labels (P3) at the bottom levels (L3)»; механізму хвоста немає — ефект від структурного виводу й EBF-нагороди.
- §12 / T12: Micro-F1, Macro-F1, EBF (Example-based F1 — використана і як нагорода, §4.1, p. 5); AUPRC на FunCat/GO незастосовний, бо немає плоского розподілу ймовірностей (§4.4, p. 8); нова метрика — частка неузгоджених передбачень (Table 6).
- §11 / T10: Yelp DAG (539; фільтри <100 бізнесів, <5 відгуків), NYT (115; 25 279/10 828), FunCat (499), GO (4 125, avg 34.9 міток) — з Table 1, p. 5.
- §13 (T13 звіряння): підпис Table 2 (p. 6) — HR-SVM Gopal & Yang 2013 «use a different hierarchy with 137 labels», тому непорівнянно з 103 — прямий доказ проблеми L_unit для RCV1.
- §5 (еволюція): RL-обхід (2019) → графові енкодери HiAGM (2020) → генеративні траєкторії LLM (R=4 знову).

## 7. Цитати ≤15 слів
- «either make local decisions regarding each label or completely ignore the hierarchy information during inference» (Abstract, p. 1)
- «HiLAP is especially beneficial to those unpopular labels at the bottom levels» (§1, p. 2)
- «they use a different hierarchy with 137 labels» (Table 2 caption, p. 6, про HR-SVM)
- «HiLAP yields an average improvement of 33.4% in Macro-F1 compared to corresponding base models» (§4.4, p. 7)
- «its predictions are always valid sub-trees of the label hierarchy» (§4.5, p. 8)

## 8. Розбіжності, застереження, зв'язки
- **max_L:** індекс — 539 (Yelp) з приміткою «dataset table»; Table 1 (p. 5) містить іще FunCat (499) і GO (4 125) — індекс пропустив нетекстові колекції. Кодую max_L = 4 125 (GO) з позначкою «non-text; N_train = 1 625»; для текстового масштабу — 539.
- **R:** підказка індексу R=4 підтверджена; вторинний R=2 зафіксовано.
- **M:** FunCat/GO — нетекстові (білкові ознаки); рубрика не має «tabular» — M=text із приміткою.
- HR-SVM/HSVM/HR-DGCNN числа в Table 2 — з Peng et al. 2018 на іншій ієрархії (137 міток) — не порівнювати напряму (підпис Table 2).
- HMCN перереалізовано (порядок зваженої суми й сигмоїди; Appendix B, Table 7, p. 13) — числа HMCN у Tables 2–4 не збігаються з оригіналом Wehrmann 2018.
- Код і дані: https://github.com/morningmoni/HiLAP (§1, p. 1) → code_available=true.
- Зв'язки: TD-SVM = Liu et al. 2005 (liu2005support) як top-down base-line; Cai & Hofmann 2004 (cai2004hierarchical) цитовано як приклад «unrealistic assumptions» традиційних глобальних моделей (§1, p. 2); HR-SVM = gopal2013recursive; HiAGM (zhou2020hiagm) і HiMatch (chen2021himatch) порівнюються з HiLAP-RL (83.30 / 60.10).
