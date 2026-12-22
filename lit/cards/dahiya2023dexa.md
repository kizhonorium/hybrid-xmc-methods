# dahiya2023dexa — DEXA: Deep Encoders with Auxiliary Parameters (двоенкодер NGAME + K ≪ L допоміжних векторів, спільних усередині навчених кластерів міток)

**Бібл.:** Dahiya K., Yadav S., Sondhi S., Saini D., Mehta S., Jiao J., Agarwal S., Kar P., Varma M. Deep Encoders with Auxiliary Parameters for Extreme Classification. KDD 2023. DOI: 10.1145/3580305.3599301 · статус: verified (Crossref)
**Повний текст:** прочитано повністю (KDD-версія, 10 с.: анотація, §1–7, Табл. 1–9, Fig. 1–3; додаткові Табл. 10–15 — недоступні)

## 1. Проблема, яку розв'язує
Модульне навчання «енкодер → класифікатор» неявно припускає w_l ≈ E_θ(z_l), тобто що текст мітки достатньо описує її класифікатор (§4, p. 4). У короткотекстових задачах є **семантичний розрив** Δ_l = w_l* − E* z_l (§5, p. 6): «Acta Senatus» релевантна «Senate», хоча тексти не збігаються (§1, p. 2). Сіамське навчання енкодера «may learn a distorted encoder as the model parameters θ twist themselves» (§4, p. 4), а покласифікаторні поправки η_l у Module II (SiameseXML-стиль) уже не рятують. L поправок у Module I — надто дорого.

## 2. Метод
Постулат: «“related” labels may have similar correction terms» — w_l − E_θ(z_l) ≈ w_m − E_θ(z_m) (§4, p. 4). Реалізація: (1) попередньо навчені вбудовування міток E_θ0(z_l) кластеризуються «hierarchical balanced k-means clustering [SiameseXML] to create K balanced label clusters», K ≪ L, диз'юнктних (C_i ∩ C_j = ∅, ∪ C_k = [L]; Module I, p. 4); (2) кожному кластеру — допоміжний вектор a_k ∈ R^D; під час навчання енкодера класифікатор мітки апроксимується як w_l = 𝔑(E_θ(z_l) + a_{C(l)}) (eq. p. 4), тобто мітки кластера ділять спільну поправку; втрата — in-batch тріплетна з жорсткими негативами NGAME (p. 4, 8); (3) Module II — навчання класифікаторів W; допоміжні вектори після навчання не зберігаються — «do not add to DEXA's overall model size» (p. 4). **Head Label Partitioning:** K̂ голових міток (≥50 навчальних прикладів) отримують по власному кластеру, решта L−K̂ розбиваються на K−K̂ (p. 5) — «mild improvements». Вивід: MIPS-структура над {w_l}, шортлист ≈100 = O(log L), комбінація з оцінкою подібності; O(B + D log L) (p. 5). Динамічне переклacтерування дало лише «marginal gains» (p. 4). Теорія (Lemma 1, p. 6): норма градієнта енкодера в оптимумі обмежена внутрішньокластерною дисперсією семантичного розриву σ_k² замість Σ‖Δ_l‖² — «faithful encoder recovery so long that those (large) semantic gaps are similar» (p. 6); межа узагальнення залежить від K, а не L (p. 5). Енкодер — DistilBERT-base (p. 4); Table 5 показує узагальнення на Bag-of-embeddings, Bi-GRU, MiniLM, BERT.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 2 | label-features | text | stated (P, G, W, M) / inferred (R) |
- **P=disjoint** — «K ≪ L disjoint label clusters … C_i ∩ C_j = ∅ and ∪ C_k = [L]» (Module I, p. 4). Застереження: розбиття НЕ звужує кандидатів (шортлист — MIPS над усіма w_l, p. 5), а тільки зв'язує параметри; це «партиція як носій параметрів», нова роль для T9.
- **G=learned** — ієрархічний збалансований k-means над попередньо навченими вбудовуваннями міток Z̄ (p. 4); Table 7 (p. 8) порівнює з центроїдами документів X̄; жодної зовнішньої таксономії ніде не згадано.
- **R=2** — структура ЖОРСТКО вбудована в параметризацію навчальної мети: w_l = 𝔑(E_θ(z_l) + a_{C(l)}) — усі мітки кластера мають одну й ту саму поправку (p. 4); окремого доданка втрат немає (втрата — тріплетна), тому не R=3; це жорсткий аналог recursive regularization / GLaS (R=3, м'який штраф). Підказки індексу суперечливі: xmc-dense-llm R=0 (відкинуто — кластери входять у навчання), xmc-tree-hybrid R=3 — див. §8.
- **W=label-features** — класифікатор будується з тексту мітки E_θ(z_l) (двоенкодер) + кластерна поправка, що компенсує семантичний розрив; голові мітки отримують окремі поправки (p. 5). Явного зважування/схильностей немає; PSP@k — лише як метрика.
- **M=text** — назви товарів, статті Вікіпедії, запити ORCAS, запити→ключові слова (Table 1, p. 6; §6, p. 7).

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| LF-AmazonTitles-131K | 131 073 | 294 805 | Table 1, p. 6 |
| LF-AmazonTitles-1.3M | 1 305 265 | 2 248 619 | Table 1, p. 6 |
| ORCAS-800K (запит → URL) | 799 953 | 7 371 396 | Table 1, p. 6 |
| LF-Amazon-131K / LF-WikiSeeAlso-320K / LF-Wikipedia-500K (довгий текст) | 131 073 / 312 330 / 501 070 | 294 805 / 693 082 / 1 813 391 | Table 1, p. 6 |
| SponsoredSearch-40M (приватний) | ≈40 000 000 (точне L не надруковано) | — | Abstract, p. 1; Fig. 2, p. 5; §6, p. 7 |
**max_L:** 40 000 000 (SponsoredSearch-40M; анотація «40 million labels», Fig. 2 caption, p. 5; точне число не надруковане); найбільший табульований — 1 305 265 (Table 1, p. 6). Індекс — 40M з анотації; підтверджено. Хвіст: 5,15 / 4,68 прикладів на мітку (Table 1); «tail labels are often relevant to less than 10 training points» (p. 5).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / PSP@1 вбудовувань, DEXA (NGAME 45.82 / 33.03; SiameseXML 43.80 / 21.64; ECLARE 38.80 / 22.25; DECAF 41.07 / 17.43; ANCE 46.44 / 31.91) | 51.92 / 32.96 | LF-AmazonTitles-1.3M | Table 2, p. 6 |
| P@1 / PSP@1, DEXA (NGAME 42.61 / 38.27; ECLARE 33.42 / 30.40; DECAF 33.51 / 27.93; RocketQA 42.75 / 39.97) | 44.76 / 39.29 | LF-AmazonTitles-131K | Table 2, p. 6 |
| P@1 / PSP@1, DEXA (NGAME 77.92 / 50.99; DECAF 71.64 / 33.02; ECLARE 63.41 / 29.64) | 79.99 / 50.15 | LF-Wikipedia-500K | Table 3, p. 7 |
| P@1 / PSP@1, DEXA (NGAME 43.58 / 30.59; ANCE 44.35 / 30.32) | 46.57 / 32.38 | LF-WikiSeeAlso-320K | Table 3, p. 7 |
| P@1 / PSP@1, DEXA (NGAME 45.35 / 38.53) | 46.64 / 38.83 | LF-Amazon-131K | Table 3, p. 7 |
| P@1 / PSP@1 / R@10, DistilBERT → +AP | 72.47 / 58.70 / 87.84 → 74.98 / 60.27 / 89.77 | ORCAS-800K | Table 4, p. 7 |
| #кластерів 4 096 / 65 536 / 131 072 (без HLP) → P@1; PSP@1 | 48.33 / 50.28 / 51.47; 33.20 / 33.21 / 32.74 | LF-AmazonTitles-1.3M | Table 6, p. 7 |
| 65 536 + HLP / 131 072 + HLP → P@1; PSP@1 | 51.92 / 52.51; 32.96 / 32.82 | LF-AmazonTitles-1.3M | Table 6, p. 7 |
| Кластеризація: k-means Z̄ / збаланс. k-means X̄ (центроїди) / збаланс. Z̄ / + LP → P@1; PSP@1 | 43.28 / 43.16 / 44.48 / 44.76; 38.41 / **33.87** / 39.26 / 39.29 | LF-AmazonTitles-131K | Table 7, p. 8 |
| Час навчання, год: NGAME vs DEXA | 41.93 vs 42.75 (Wiki-500K); 75.53 vs 76.62 (1.3M); модель 1.82 / 4.71 GB однакова | LF-Wikipedia-500K; LF-AmazonTitles-1.3M | Table 8, p. 8 |
| Recall@200 виграш над NGAME (K ≈ L/40; MiniLM-L3 + AP ≈ DistilBERT) | +7–15 % | SponsoredSearch-40M | Fig. 2, p. 5 |
| Виграш вбудовувань над NGAME | +2.5–5.5 % | LF-AmazonTitles-1.3M | Fig. 3, p. 8 |
| З екстремальними класифікаторами — над XR-Transformer, LightXML, AttentionXML, MACH, SiameseXML | до +21 % (Табл. 13–14 у додатку) | — | §6, p. 8 |
| Складність виводу | O(B + D log L), шортлист ≈100 через MIPS | — | §4, p. 5 |

## 6. Що бере огляд
- §7.5 / §7.6: нова функція кластерів міток — не індекс, а **носій спільних параметрів** для компенсації семантичного розриву між текстом мітки та її класифікатором; теоретично — узагальнення залежить від K, не L (p. 5).
- §7.3 / T6: ⟨disjoint, learned, 2, label-features, text⟩; hybrid=true (трансформерний двоенкодер + MIPS-індекс + кластери міток); partition_pipeline=false; max L = 40M (анотація/Fig. 2).
- §8.5 / T9: диз'юнктність — так; подібність — вбудовування тексту міток Z̄ (краще за центроїди документів X̄: PSP@1 39.26 vs 33.87, Table 7, p. 8 — прямий контраргумент до вибору DECAF); задана таксономія — ні; баланс — ієрархічний збалансований k-means; голова (≥50 прикладів) — окремі кластери; m=1; кластери відкидаються після навчання; вплив на хвіст — PSP@1 майже не змінюється з K (Table 6), виграш DEXA — переважно P@k.
- §9: важливе застереження — DEXA виграє за P@k, але за PSP@1 NGAME трохи вищий на 1.3M (33.03 vs 32.96) і Wikipedia-500K (50.99 vs 50.15), RocketQA вищий на 131K (39.97 vs 39.29); автори стверджують, що DEXA «seems to avoid this trade-off» голова/хвіст (§7, p. 9) — на основі Табл. 15 у додатку, недоступної.
- §7.8 / T7: нульові накладні витрати на розмір моделі й час навчання (Table 8, p. 8).
- §11 / T10: ORCAS-800K (799 953 міток; 7,37M документів) — нова колекція; §12 / T12: P@k, PSP@k, N@k, PSN@k, R@10; Recall@200 як основна метрика спонсорованого пошуку (p. 8).

## 7. Цитати ≤15 слів
- «“related” labels may have similar correction terms» (§4, p. 4)
- «may learn a distorted encoder as the model parameters θ twist themselves» (§4, p. 4)
- «do not add to DEXA's overall model size» (§4, p. 4)
- «generalization bounds that entirely independent of the number of labels L» (§5, p. 5)
- «faithful encoder recovery so long that those (large) semantic gaps are similar» (§5, p. 6)
- «DEXA also seems to avoid a commonly-observed trade-off» (§7, p. 9)

## 8. Розбіжності, застереження, зв'язки
- Індекс: taxonomy_conflict=true — xmc-dense-llm ⟨none, none, 0, none⟩ vs xmc-tree-hybrid ⟨disjoint, learned, 3, label-features⟩. Текст: диз'юнктні навчені кластери входять у навчальну мету через спільні a_k (p. 4) → ⟨disjoint, learned⟩ і W=label-features підтверджено; R: жодного окремого доданка втрат (тріплетна втрата з жорсткими негативами NGAME), структура — жорстке зв'язування параметрів → кодую R=2; R=3 — прийнятне альтернативне прочитання («recursive regularization» у жорсткій формі), R=0 — відкинуто. Залишаю на арбітраж.
- max_L: 40M — лише з анотації та підпису Fig. 2 (p. 5), точне L і N не надруковані (приватний датасет); табульований максимум 1 305 265.
- Table 2/3: NGAME має вищий PSP@1 на 1.3M і Wikipedia-500K — «до 6 % точніше» з анотації стосується P@k.
- Table 7 (p. 8): кластеризація за центроїдами документів (як у Parabel/DECAF) втрачає 5,4 п. PSP@1 проти вбудовувань тексту міток — розходиться з висновком DECAF (p. 4), що центроїди кращі за текст міток; різниця — там кластери індексують, тут зв'язують параметри.
- «DEXA» — назва методу всередині статті, не в заголовку.
- Код: https://github.com/Extreme-classification/dexa (Abstract) → code_available=true.
