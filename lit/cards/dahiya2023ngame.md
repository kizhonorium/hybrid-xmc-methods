# dahiya2023ngame — NGAME: Negative Mining-aware Mini-batching for Extreme Classification

**Бібл.:** Dahiya K., Gupta N., Saini D., Soni A., Wang Y., Dave K., Jiao J., K G., Dey P., Singh A., Hada D., Jain V., Paliwal B., Mittal A., Mehta S., Ramjee R., Agarwal S., Kar P., Varma M. NGAME: Negative Mining-aware Mini-batching for Extreme Classification. WSDM 2023, pp. 258–266. DOI 10.1145/3539597.3570392; arXiv 2207.04452 · статус: verified (Crossref; текст картки — arXiv v1, 10 Jul 2022)
**Повний текст:** прочитано повністю (lit/text/dahiya2023ngame.txt, 135 660 байт, з додатками A–E)

## 1. Проблема, яку розв'язує
Глибока XC із щільними вбудовуваннями точок і міток масштабується до мільйонів міток лише завдяки видобутку негативів. Task-aware-схеми (ANCE, SiameseXML) переобчислюють ANNS-індекс і витягують важкі негативи для кожної точки — «memory overheads of popular negative mining techniques often force mini-batch sizes to remain small» (Abstract): батчі малі, збіжність повільна, трансформерні Siamese-енкодери на десятках мільйонів міток не тренуються. Хвіст: більшість міток мають < 10 навчальних точок (§1).

## 2. Метод (механізм)
- **Negative Mining-aware Mini-batching (Algorithm 1).** Кожні τ кроків поточні вбудовування ПРИКЛАДІВ E_θ(x_i) кластеризуються у ⌈N/C⌉ кластерів по ≈C точок («Cluster current data point embeddings», крок 3); міні-батч розміру S = ⌈S/C⌉ випадкових кластерів. Позитиви сусідів по батчу стають важкими негативами: Definition 2 ((r,ε)-good clustering) і Theorem 1 (Negative Mining Guarantee) обмежують імовірність пропустити r-важкий негатив; Theorem 2 — збіжність. Параметр C — навчальний curriculum: «Using C = 1 makes NGAME identical to vanilla in-batch negative mining», C→N еквівалентно ANNS-видобутку (§3). Накладні витрати — лише періодична кластеризація: 6 с проти 1131 с/епоху в ANCE (LF-Wikipedia-500K, Table 5).
- **Модульне навчання M1/M2 (DeepXML-стиль).** Класифікатор w_l = E_θ(z_l) + η_l: у M1 η_l = 0 — Siamese-навчання енкодера на тексті міток z_l; у M2 енкодер заморожено, W ініціалізовано E_θ̂(z_l), вчаться лише залишки. Автори: це «makes more effective use of label text during training that benefits rare labels» зі «scant supervision» (§3 Benefits of Modular Training). Двоетапність дає +7 % P@1 проти наскрізного BERTXML (§4).
- **Вивід.** MIPS-структура над навченими класифікаторами {w_l}; для шортлисту зливаються бали класифікатора й Siamese-бали E_θ(z_l)ᵀE_θ(x_t) через невелику fusion-мережу F (Appendix C); час виводу O(b + D log L) (Appendix D).
- **Гібридизація:** трансформерний Siamese-енкодер (DistilBERT-клас) + OvA-класифікатори + MIPS/ANN-індекс на виводі; кластеризація простору ПРИКЛАДІВ (не міток) як пристрій батчування. Навчено PR-85M (85 млн міток, 240 млн точок) за 50 год на 6×A100 (§3).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | label-features | text | inferred (P, R за правилом рубрики), stated (W) |
- **P = none:** мітки не розбиваються; кластеризуються приклади (instance-partition, Algorithm 1); на виводі — двоенкодер/класифікатори + MIPS (§3 Inference Pipeline), тобто «dual-encoder+ANN» ⇒ none.
- **G = none:** структура лише над прикладами, перебудовується кожні τ кроків; зовнішньої таксономії немає.
- **R = 0:** у навчанні жодна структура міток не бере участі; кластери прикладів — пристрій видобутку негативів; MIPS-індекс над w_l діє лише на виводі (роль індексу швидкості, вторинна R=1).
- **W = label-features:** заявлений механізм для рідкісних міток — текст мітки як ініціалізація/сурогат класифікатора (§3); PSP@k до +15 % (§4). Перезважування/propensity у втраті немає.
- **M = text:** заголовки (LF-AmazonTitles-*), повні тексти (LF-Amazon-131K, LF-WikiSeeAlso-320K, LF-Wikipedia-500K), PR-85M (вебсторінка → пошуковий запит).

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| LF-AmazonTitles-131K | 131,073 | 294,805 | Table 1 |
| LF-AmazonTitles-1.3M | 1,305,265 | 2,248,619 | Table 1 |
| LF-Amazon-131K | 131,073 | 294,805 | Table 1 |
| LF-WikiSeeAlso-320K | 312,330 | 693,082 | Table 1 |
| LF-Wikipedia-500K | 501,070 | 1,813,391 | Table 1 |
| PR-85M (пропрієтарний, реклама) | > 85,000,000 | ≈ 240,000,000 | §3 («more than 85 million labels», «240 million training data points»); Table 4 |
**max_L:** > 85 000 000 (PR-85M, §3/Table 4; точне число не надруковано); найбільший публічний — 1,305,265 (Table 1).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / PSP@1 / TT (год, 1×V100) | 84.01 / 41.25 / 54.88 | LF-Wikipedia-500K | Table 2 |
| P@1 / PSP@1 | 47.65 / 33.83 | LF-WikiSeeAlso-320K | Table 2 |
| P@1 / PSP@1 | 46.53 / 38.53 | LF-Amazon-131K | Table 2 |
| P@1 / PSP@1 / TT | 56.75 / 29.18 / 97.75 (ANCE: 53.32 / 31.47 / 447.25) | LF-AmazonTitles-1.3M | Table 3 |
| P@1 / PSP@1 / TT | 46.01 / 38.81 / 12.59 | LF-AmazonTitles-131K | Table 3 |
| P@1 / R@5 / PSP@1 | 30.77 / 33.82 / 24.90 (ANCE PSP@1 26.48) | PR-85M | Table 4 |
| Накладні витрати вибірки/епоху | 6 с (NGAME) vs 1131.22 с (ANCE); частка 1.00 vs 1.59 | LF-Wikipedia-500K | Table 5 |
| Накладні витрати вибірки/епоху | 12 с vs 262.16 с; 1.01 vs 3.10 | LF-AmazonTitles-1.3M | Table 5 |
| Приріст точності | до 16 % (P@1), +3 % відбір запитів, +23 % CTR (A/B) | — | Abstract |
| Двоетапне vs наскрізне | +7 % P@1 проти BERTXML | — | §4 |
| Оновлення ANNS для 85M міток | ANCE 4 год vs NGAME < 1 год | PR-85M | §3 |

## 6. Що бере огляд
- §5 (еволюція): перехід від ANNS-видобутку негативів (ANCE/SiameseXML) до батч-кластеризації — сублінійність переноситься з індексу над мітками в структуру батчів над прикладами.
- §7.3: контраст «розбиття міток (Parabel/XR-Transformer) vs розбиття прикладів (NGAME)» — обидва є кластеризацією, але лише перше є P≠none.
- §7.6 (двоенкодери): модульна схема M1→M2 і злиття балів; §7.8: Table 5 (накладні витрати) і O(b + D log L) — для T7.
- §9 (хвіст): текст мітки як сурогат класифікатора (W=label-features); PSP@1 на 1.3M нижчий за ANCE (29.18 vs 31.47, Table 3) — приріст хвоста не універсальний.
- T6 (концепт-матриця), T7 (складність), T10 (колекції, PR-85M як найбільший L у секції), T13 (звіряння «до 16 %»).

## 7. Цитати ≤15 слів
- «memory overheads of popular negative mining techniques often force mini-batch sizes to remain small» — Abstract.
- «offers provably accurate in-batch negative samples» — Abstract.
- «Cluster current data point embeddings» — Algorithm 1, крок 3.
- «makes more effective use of label text during training that benefits rare labels» — §3 Benefits of Modular Training.
- «NGAME offers O(b + D log L) time inference» — §3 Inference Pipeline (Appendix D).
- «Using C = 1 makes NGAME identical to vanilla in-batch negative mining» — §3 Curriculum Learning.

## 8. Розбіжності, застереження, зв'язки
- Індексна нотатка про «кластеризацію точок» і «ANNS-шортлист» підтверджена текстом (Algorithm 1; §3 Inference Pipeline: MIPS над класифікаторами).
- Конфлікт підказок W (none ×2 vs label-features) розв'язано текстом на користь label-features (§3).
- max_L: PR-85M дає лише «more than 85 million» — у T10 позначати як «> 85M (approx.)»; публічний максимум 1,305,265.
- TT у Tables 2–3 — на 1×V100; PR-85M — 6×A100 (§3): не змішувати в T7.
- Зв'язки: DEXML (gupta2024dexml) використовує NGAME-енкодер і критикує двоетапність; UniDEC (kharbanda2025unidec) переймає NGAME-батчування; PRIME (dahiya2025prototypical) — NGAME-негативи; RAEXMC (wang2025raexmc) порівнює TT з NGAME DE+OVA.
- Код: URL у тексті не надруковано (code_available = null).
