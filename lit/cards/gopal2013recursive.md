# gopal2013recursive — Recursive Regularization for Large-scale Classification with Hierarchical and Graphical Dependencies (HR-SVM / HR-LR)

**Бібл.:** Gopal S., Yang Y. Recursive regularization for large-scale classification with hierarchical and graphical dependencies. KDD 2013, pp. 257–265. DOI: 10.1145/2487575.2487644 · статус: verified (Crossref). Попередня версія — LSHTC Workshop, ECML 2012 (виноска *, p. 1).
**Повний текст:** прочитано повністю (pdftotext -layout копії з CMU; 9 сторінок PDF; тут «p. k» = сторінка PDF, ACM-сторінка = 256 + k).

## 1. Проблема, яку розв'язує
Два виклики HC: використати залежності між класами й лишитися масштабованим на великих ієрархіях (Abstract, p. 1). Мотивація — розрідженість даних: ODP містить >4,4 млн сторінок у 766 930 класах з >10 рівнями (§1, p. 1); «76% of the class-labels in the Yahoo! Directory have less than 5 positive instances» (§1, p. 1, з посиланням [22] = Liu et al. 2005) і 72 % класів ODP мають <4 позитивних прикладів (§1, p. 1). «Pachinko-machine» top-down моделі ([11],[36],[22],[18]) використовують ієрархію лише для розбиття навчальних даних (§1, p. 1); глобальні структуровані моделі ([31] HSVM, [6] Cai & Hofmann, [40] OT) показані «on small datasets» і не вміщують параметри всіх класів у пам'ять (§1, p. 2). Xue et al. 2008 [34] згадано як «data-driven pruning strategy … for reducing the size of the original hierarchy» (§1, p. 2).

## 2. Метод
Кожен вузол n ∈ N (внутрішні й листкові) має вектор параметрів w_n; емпіричний ризик рахується лише на листках T (eq. 1, §2, p. 3). Ієрархія входить у **регуляризатор**: λ(W) = Σ_{n∈N} ½‖w_n − w_{π(n)}‖², де π(n) — батько n (eq. після (1), §2, p. 3) — параметри вузла притягуються до параметрів батька в евклідовій нормі; два варіанти — HR-SVM (hinge, eq. 2) і HR-LR (логістична втрата, eq. 3) (§2, p. 3). Для графових залежностей (Wikipedia) регуляризатор узагальнено до Σ_{(i,j)∈E} ½‖w_i − w_j‖², а в підзадачі вузла w_n притягується до середнього сусідів m = (1/S_n)Σ_j w_j (§3.4, eq. 10, p. 5). Оптимізація — блочний координатний спуск по вузлах: підзадача вузла — SVM зі зсунутим регуляризатором, розв'язувана двоїстим координатним спуском [17], вартість оновлення однієї α_i — O(#nnz у x_i) (§3.2, p. 4). Паралелізація: при фіксованих параметрах непарних рівнів усі парні рівні незалежні (і навпаки) (§3.3, p. 4); для графів — розфарбування графа (хроматичне число K; для ієрархій K=2) або наближена повністю паралельна схема (§3.4, p. 5). Hadoop-кластер: вузли по 8 ядер/16 ГБ, ≈300 ядер-мапперів і 220 ядер-редюсерів (§3.3, p. 5). Інстанси на внутрішньому вузлі → під ним породжується новий листок (§2, p. 2) — це змінює одиницю підрахунку L (див. §8). На виводі — плоскі OvR-рішення по листках; для мультиміткових наборів — instance-based cut-off з [15] (§4.2, p. 6). Гібридизації в сенсі рубрики немає (лінійні per-node моделі + структурний регуляризатор).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | text | stated (G, R, M) / inferred (P, W) |
- **P=none** — простір міток не розбивається: класифікатор кожного листка бачить усі M інстанси (eq. 2–3, p. 3); ієрархія використана лише в регуляризаторі й у розкладі паралелізації, не для звуження кандидатів.
- **G=given-taxonomy** — ODP/DMOZ (LSHTC), IPC (WIPO), RCV1, Wikipedia-граф категорій (§4.1, pp. 5–6); жодного навченого дерева.
- **R=3** — явний доданок втрат, зважений структурою: «incorporate the hierarchical dependencies … into the regularization structure of the parameters» (Abstract, p. 1); саме «recursive regularization» рубрика називає взірцем R=3. Факторизації (R=2) немає: «there are no constraints that maximizes the margin between correct and incorrect predictions» (§2, p. 3).
- **W=none** — жодного перезважування чи схильностей; мотивація «enable classes with very few training instances to pool in information» (§2, p. 3) реалізована лише через регуляризатор, приріст на хвості вимірюється тільки Macro-F1 (§5.1, p. 7).
- **M=text** — 8 із 9 колекцій текстові; CLEF — ієрархічна колекція медичних рентген-зображень із 89 ознаками (Table 1, p. 5; §4.1, p. 5) — тобто метод модально-агностичний на векторних ознаках, але «cross-modal» у сенсі рубрики немає.

## 4. Датасети й масштаб
| Колекція | L (#Class-Labels) | N (train) | #Features | Avg міток/інстанс | Джерело |
|---|---|---|---|---|---|
| CLEF (рентген) | 87 | 10 000 | 89 | 1 | Table 1, p. 5 |
| RCV1 | 137 | 23 149 | 48 734 | 3.18 | Table 1, p. 5 |
| IPC | 552 | 46 324 | 541 869 | 1 | Table 1, p. 5 |
| LSHTC-small | 1 563 | 4 463 | 51 033 | 1 | Table 1, p. 5 |
| DMOZ-2010 | 15 358 | 128 710 | 381 580 | 1 | Table 1, p. 5 |
| DMOZ-2012 | 13 347 | 383 408 | 348 548 | 1 | Table 1, p. 5 |
| DMOZ-2011 | 27 875 | 394 756 | 594 158 | 1.03 | Table 1, p. 5 |
| SWIKI-2011 (DAG) | 50 312 | 456 886 | 346 299 | 1.85 | Table 1, p. 5 |
| LWIKI (неорієнтований граф) | 614 428 | 2 365 436 | 1 617 899 | 3.26 | Table 1, p. 5 |
Мультиміткові: RCV1, DMOZ-2011, SWIKI-2011, LWIKI; решта — одна мітка на інстанс (§4.1, p. 6). Глибина ієрархій у статті не табульована (лише ODP «more than 10 levels», §1, p. 1).
**max_L:** 614 428 (Table 1, p. 5; LWIKI). L_unit: «#Class-Labels» після процедури породження листків для інстансів на внутрішніх вузлах (§2, p. 2) — тому RCV1 = 137, а не 103; у §1 (p. 2) той самий LWIKI названо «wikipedia with 300,000 classes» — внутрішня розбіжність статті (див. §8).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Macro-F1 / Micro-F1, HR-SVM (LSHTC published: 18.68 / 34.67) | 22.31 / 38.08 | LWIKI | Table 2, p. 7 |
| Macro-F1 / Micro-F1, HR-SVM (LSHTC published: 26.48 / 38.85) | 25.69 / 43.73 | DMOZ-2011 | Table 2, p. 7 |
| Macro-F1 / Micro-F1, HR-SVM (published: 23.16 / 37.39) | 28.72 / 41.79 | SWIKI-2011 | Table 2, p. 7 |
| Macro-F1, SVM → HR-SVM | 19.89 → 22.31 | LWIKI | Table 3, p. 8 |
| Macro-F1, SVM → HR-SVM | 48.59 → 53.92†† | CLEF | Table 3, p. 8 |
| Macro-F1, SVM → HR-SVM | 54.72 → 56.56† | RCV1 | Table 3, p. 8 |
| Macro-F1, HBLR (найкраща, але у 7.3× повільніша за HR-SVM) | 59.65 / 51.06 / 30.81 | CLEF / IPC / LSHTC-small | Table 3, p. 8; §5.2, p. 7 |
| Macro-F1, TD (pachinko) vs HR-SVM | 20.01 vs 28.94 | LSHTC-small | Table 3, p. 8 |
| Час навчання SVM / HR-SVM / LR / HR-LR, хв | 1114.23 / 2230.54 / 2134.46 / 7282.09 | LWIKI | Table 4, p. 9 |
| Сповільнення HR-SVM vs SVM; HR-LR vs LR (середнє) | 1.92× ; 2.87× | усі | §5.2, p. 7 |
| HSVM / OT vs HR-SVM (час) | ≈3.5× (CLEF), ≈86× (LSHTC-small) повільніші; далі не навчаються | CLEF, LSHTC-small | §5.2, p. 7; Table 4, p. 9 |
| Вартість оновлення α_i | O(#nnz x_i) | — | §3.2, p. 4 |
| Прискорення паралелізації | «close to linear in the number of processors» | — | §1, p. 2 |

## 6. Що бере огляд
- §8.2 (межа масштабу HTC): найбільший задокументований L для явного ієрархічного регуляризатора на лінійних моделях — 614 428 (LWIKI), 2.37 млн інстансів, 37 год на Hadoop-кластері ≈300 ядер (Table 1, p. 5; Table 4, p. 9; §1, p. 2). Точка «R=3 на 10^5–10^6» для аргументу, що структурно-обізнані втрати масштабуються, але коштують ~2–3× часу навчання плоскої OvR.
- §7.1 / T6: ⟨none, given-taxonomy, 3, none, text⟩; hybrid=false; partition_pipeline=false; uses_tree_distance=false (лише ребро батько–дитина; це Лапласіан дерева над параметрами, а не d_T між мітками).
- §8.1 (ролі): канонічне протиставлення «ієрархія лише для розбиття даних» (pachinko, TD) ↔ «ієрархія в регуляризаторі» (HR) ↔ «ієрархія у структурованій маржі» (HSVM/Cai-Hofmann/OT); показано, що останні не масштабуються за LSHTC-small (Table 3, p. 8).
- §8.4 / T8: джерело штрафу — евклідова відстань параметрів вузла й батька (або середнього сусідів у графі); d_T — ні; n_l — ні; single/multi-label — обидва; max L = 614 428; partition-конвеєр — ні; модальність — текст (+1 рентген-колекція на векторних ознаках); метрика приросту — Macro-F1/Micro-F1 (сумарно «especially in Macro-F1», §5.1, p. 7).
- §9 (хвіст): мотивація через 76 %/72 % класів з <5/<4 прикладами (§1, p. 1), але жодної розбивки результатів за частотою — тільки Macro-F1 як проксі.
- §11 / T10: LSHTC-колекції (DMOZ-2010/2011/2012, LSHTC-small), SWIKI/LWIKI, IPC, RCV1, CLEF — з L, N, D̂ і avg міток/інстанс (Table 1, p. 5).
- §12 / T12: Micro-F1 / Macro-F1 з визначеннями (§4.3, p. 6); значущість — sign test / Wilcoxon (§5.1, p. 7).
- §5 (еволюція): наступний крок після Cai & Hofmann 2004 і Liu 2005 — регуляризатор замість структурованої маржі заради масштабу; попередник recursive-regularization-доданку в HiAGM (Zhou 2020 явно використовує λ·L_r за Gopal & Yang).

## 7. Цитати ≤15 слів
- «encouraging classes nearby in the hierarchy to share similar model parameters» (Abstract, p. 1)
- «76% of the class-labels in the Yahoo! Directory have less than 5 positive instances» (§1, p. 1)
- «The hierarchy is only used to partition the training data» (§1, p. 1, про pachinko-моделі)
- «wikipedia with 300,000 classes and 2 Million training instances in a matter of 37 hours» (§1, p. 2)
- «there are no constraints that maximizes the margin between correct and incorrect predictions» (§2, p. 3)
- «further push (especially in Macro-F1) beyond the performance of the baseline methods» (§5.1, p. 7)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy, 3, none, text⟩ підтверджена текстом без конфлікту.
- **L_unit:** індекс припускав, що 137 для RCV1 «включає внутрішні вузли»; текст натомість описує породження нового листка під кожним внутрішнім вузлом з інстансами (§2, p. 2), тобто 137 — кількість листків після цієї трансформації (inferred). У §1 (p. 2) LWIKI названо «300,000 classes», тоді як Table 1 (p. 5) дає 614 428 — внутрішня розбіжність статті; можливо, 300 K — класи з навчальними інстансами. У T10/T13 фіксую обидва числа.
- HBLR (Gopal et al., NIPS 2012) точніший за HR-SVM на CLEF/IPC/LSHTC-small, але «on an average 7.3x slower» і не застосовний до графів (§5.2, p. 7) — HR обрано як компроміс точність/масштаб.
- Регуляризатор — «hard parameter-tying» лише через евклідову близькість; жодного зваження за глибиною чи розміром класу (n_l) — це відрізняє його від пізніших HXE / зважених за d_T втрат.
- Секція §5.1 (p. 7): для DMOZ/SWIKI/LWIKI тести значущості неможливі — істинні тестові мітки закриті онлайн-системою LSHTC.
- Код: у тексті посилання на репозиторій немає (лише SGD-бібліотека Bottou [1]) → code_available=false.
- Gopal & Yang цитують Liu et al. 2005 [22] і Xue et al. 2008 [34] — використано як текстові свідчення для карток liu2005support і xue2008deep (у яких повного тексту немає).
