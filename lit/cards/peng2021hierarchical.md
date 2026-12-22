# peng2021hierarchical — HE-AGCRCNN: ієрархічно-таксономічно-обізнана зважена margin-втрата для великомасштабної мультиміткової класифікації тексту

**Бібл.:** Peng H., Li J., Wang S., Wang L., Gong Q., Yang R., Li B., Yu P. S., He L. Hierarchical Taxonomy-Aware and Attentional Graph Capsule RCNNs for Large-Scale Multi-Label Text Classification. IEEE TKDE 33(6), 2021, pp. 2505–2519. DOI: 10.1109/TKDE.2019.2959991 · arXiv: 1906.04898 · статус: verified (Crossref)
**Повний текст:** прочитано повністю — але версія тексту = arXiv v1 (9 Jun 2019, 8 авторів, без Renyu Yang); сторінки нижче — за розміткою arXiv v1, не TKDE.

## 1. Проблема, яку розв'язує
Глибокі моделі мультиміткової класифікації (CNN/RNN/GCN/CapsNet) або ловлять лише локальну послідовну семантику, або лише «довгі» несуміжні зв'язки; водночас «most existing methods treat output labels as independent medoids, but ignore the hierarchical relations among them» (Abstract, p. 1). Рекурсивно-регуляризовані ієрархічні моделі (HR-SVM, HR-DGCNN) враховують таксономію, але «the computation of the above regularized models is expensive» (§1, p. 2) — час навчання «generally measured in days» (§5.8, p. 11).

## 2. Метод
Три блоки (Fig. 2, §3): (i) документ → граф-слів зі збереженням порядку → «words-matrix» (BFS/DFS-упорядкування підграфів); (ii) attentional graph capsule recurrent CNN (згортки + LSTM з блоковою увагою + capsule-мережа; DigitCaps розміру 64×3956 для EUR-Lex, §5.3, p. 9) — плоский вихід над усіма L мітками; (iii) **ієрархічно-таксономічно-обізнана зважена margin-втрата** (§4, pp. 7–8). Таксономія міток трактується як орієнтований граф-міток HG={V,E} (може мати цикли: приклад RCV1 «Economic–International trade–Arms sales», p. 7); два типи мета-шляхів («Child–Father–Child», «Father–Child–Father») керують випадковим блуканням, послідовності міток вкладаються skip-gram'ом з негативним семплінгом (eq. 6, p. 7; аналог metapath2vec/DeepWalk). Відстань між мітками — d(l,lᵢ)=1−cos(vec(l),vec(lᵢ)) (eq. 7, p. 7). Втрата — capsule margin loss, де негативний член кожної мітки k множиться на αₖ = 1 − maxₜ∈Tₛ cos(vec(t),vec(k)) — мінімальну семантичну відстань від негативної мітки до множини позитивних, — та на нормувальний фактор p із Σₖ p·αₖ = 1 (eq. 8, pp. 7–8). Тобто помилка на «далекій» негативній мітці коштує більше, ніж на сусідній по таксономії. Ієрархія використовується ЛИШЕ в навчанні; вивід — плоский. Гібридизації в сенсі рубрики немає (нейроенкодер + вкладення міток для ваг; індексу/дерева над мітками не будується).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | text | stated (G, M, R) / inferred (P, W) |
- **P=none** — вихідний шар capsule над усіма L мітками (DigitCaps 32×103 / 64×3956, §5.3, p. 9); жодного розбиття простору міток.
- **G=given-taxonomy** — таксономія RCV1 (глибина 6) і EUR-Lex (4 рівні, «typical tree structure», §5.1, p. 8; Table 1). Вкладення міток навчаються поверх ЗАДАНОЇ таксономії (мета-шляхи по ребрах батько–дитина), а не з ко-появи міток.
- **R=3** — явний доданок/множник у втраті: αₖ зважує негативний margin-член понад плоску факторизацію (eq. 8); жодної PLT/top-down факторизації (R=2 не застосовно), вивід не є структурною сутністю.
- **W=none** — мотивація ваги αₖ — дисбаланс «позитивні ≪ негативні» у документі (p. 7), а не частота міток nₗ; частота не входить ні у втрату, ні у семплінг. Найближче — «reweighting за відстанню», але це не хвостовий механізм. Підказку індексу label-features відхилено (див. §8).
- **M=text** — RCV1, EUR-Lex, Reuters-21578 (Table 1, p. 8).

## 4. Датасети й масштаб
| Колекція | L | N (train / test) | Глибина | Samples/Label | Джерело |
|---|---|---|---|---|---|
| RCV1 | 103 | 23 149 / 784 446 | 6 | 729.67 | Table 1, p. 8 |
| EUR-Lex | 3 956 | 15 449 / 3 865 | 4 | 15.59 | Table 1, p. 8 |
| Reuters-21578 (10 топіків, single→multi transfer) | 10 | 5 800 / 300 (dev 600) | — | — | Table 1, p. 8 |
**max_L:** 3 956 (EUR-Lex, Table 1, p. 8; L_unit: «Class-Labels» — дескриптори EUROVOC, як у Liu 2017 XML-CNN; частка міток <5 прикладів не надрукована).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Macro-F1 / Micro-F1, HE-AGCRCNN | 0.513 / 0.778 | RCV1 | Table 3, p. 10 |
| Macro-F1 / Micro-F1, AGCRCNN (та сама архітектура БЕЗ HE-втрати) | 0.494 / 0.769 | RCV1 | Table 3, p. 10 |
| Приріст від HE-втрати (HE-AGCRCNN − AGCRCNN) | +0.019 Macro / +0.009 Micro | RCV1 | Table 3, p. 10 (обчислено) |
| Macro-F1 / Micro-F1, HE-AGCRCNN | 0.330 / 0.688 | EUR-Lex | Table 3, p. 10 |
| Macro-F1 / Micro-F1, AGCRCNN (без HE-втрати) | 0.283 / 0.675 | EUR-Lex | Table 3, p. 10 |
| Приріст від HE-втрати | +0.047 Macro / +0.013 Micro | EUR-Lex | Table 3, p. 10 (обчислено) |
| Найкращий бейзлайн HR-DGCNN-3 (рекурсивна регуляризація) | 0.433 / 0.762 (RCV1); 0.241 / 0.649 (EUR-Lex) | — | Table 3, p. 10 |
| Час навчання (GPU), HE-AGCRCNN vs AGCRCNN | 1.119 vs 1.117 год (RCV1); 6.335 vs 6.328 год (EUR-Lex) | — | Table 5, p. 11 |
| Реконструкція графа міток за вкладеннями (мета-шляхи), Macro-F1 / Micro-F1 | 0.275 / 0.272 (RCV1); 0.168 / 0.406 (EUR-Lex) | — | §5.4, Fig. 5, p. 9 |
| Transfer single→multi, Micro-F1, HE-AGCRCNN | 0.927 | Reuters-21578 | Table 4, p. 11 |
Приріст на Macro-F1 більший, ніж на Micro-F1 (особливо на EUR-Lex: +0.047 vs +0.013) — непрямий сигнал користі для рідкісних міток, але автори НЕ роблять розрізу за частотою.

## 6. Що бере огляд
- §8.4 / T8: форма втрати — **маржинальна** (capsule margin loss, eq. 8); джерело штрафу — **відстань між мітками у ВКЛАДЕННІ таксономії** (1−cos, eq. 7; мета-шляхові блукання по заданому графу міток), тобто м'який замінник d_T, а не число ребер; uses_tree_distance = true (з позначкою «proxy»); nₗ — ні; multi-label; max L = 3 956; partition-конвеєр — ні; модальність — текст; метрика приросту — Macro/Micro-F1 (Table 3). Це найближча до XMC-масштабу (L≈4·10³) «втрата з відстанню в таксономії» у корпусі.
- §7.5 (ознаки міток): вкладення міток походять зі СТРУКТУРИ таксономії, а не з тексту міток — інший тип «ознак міток», ніж у DECAF/SiameseXML; для CPV (глибина 5, цикли відсутні) мета-шляховий підхід переноситься напряму.
- §7.8 / T7: явних формул складності немає; емпірично HE-втрата додає ≈0.001–0.007 год до навчання (Table 5), проти «днів» для рекурсивної регуляризації (p. 11).
- §11 / T10: RCV1 (103, глибина 6), EUR-Lex (3 956, глибина 4, 15.59 док./мітку) — Table 1.
- §12 / T12: Macro-F1 / Micro-F1 без ієрархічних метрик, без P@k/PSP.

## 7. Цитати ≤15 слів
- «define a novel weighted margin loss by incorporating the label representation similarity» (Abstract, p. 1)
- «the closer the edge relationship between nodes, the closer the semantic distance between labels» (§4, p. 7)
- «Note that the taxonomy network is not a strict hierarchical structure, and may contain cycles» (§4, p. 7)
- «does not add much computational time compared with the recursive regularized optimization models» (§5.8, p. 11)

## 8. Розбіжності, застереження, зв'язки
- **Версія тексту:** файл = arXiv v1 (2019), 8 авторів; індекс/Crossref — TKDE 2021, 9 авторів (додано Renyu Yang). Сторінки цитовано за arXiv v1; таблиці й рівняння в TKDE-версії можуть мати інші номери.
- **W:** підказка індексу — label-features; відхилено, бо вкладення міток не подаються на вхід класифікатора і не є механізмом хвоста, а лише формують ваги αₖ у втраті. Кодую W=none; альтернативне прочитання — «reweighting (за відстанню, не за частотою)».
- **hybrid:** індекс має вісь «hybrid»; за рубрикою — ні (нейроенкодер + вкладення міток для ваг; ані дерева, ані ANN-індексу як компонента). hybrid=false.
- **uses_tree_distance:** строго — відстань не є d_T (кількість ребер), а 1−cos між skip-gram-вкладеннями, навченими на мета-шляхових блуканнях по таксономії; автори самі називають її «approximate» (§5.4, p. 9). Кодую true з позначкою «proxy» — у T8 слід писати «d_T через вкладення».
- Реконструкція графа міток за вкладеннями дає лише Macro-F1 0.168–0.275 (§5.4) — тобто проксі d_T досить шумний; на EUR-Lex різниця між мета-шляховим і звичайним блуканням мала, «because the taxonomy label structure of EUR-Lex is a hierarchical tree» (p. 9).
- Код: посилання лише на чужі репозиторії (capsule_text_classification Zhao; «source codes of these models released by authors», §5.2) — власний код не заявлено → code_available=false.
- Порівняння: рекурсивна регуляризація (Gopal & Yang 2013; HR-DGCNN Peng 2018) — R=3 через штраф на близькість ВАГ батька/дитини; тут — R=3 через штраф на відстань МІТОК у виході. Обидва без nₗ.
