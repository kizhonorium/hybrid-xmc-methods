# mittal2022mufin — Multi-modal Extreme Classification (MUFIN)

**Бібл.:** Mittal A., Dahiya K., Malani S., Ramaswamy J., Kuruvilla S., Ajmera J., Chang K.-h., Agarwal S., Kar P., Varma M. Multi-modal Extreme Classification. CVPR 2022, pp. 12383–12392. DOI 10.1109/CVPR52688.2022.01207 · arXiv 2309.04961 · статус: verified (crossref)
**Повний текст:** прочитано повністю (arXiv v1 з додатками, `lit/text/mittal2022mufin.txt`, 114 K симв.; читано анотацію, §1, §3 (Modules I–IV), §4, Table 1–2, Fig. 4, дод. A–C, Limitations)

## 1. Проблема, яку розв'язує
Мультимодальна категоризація (рекомендація «товар→товар», передбачення bid-запитів для реклами) переформульована як екстремальна класифікація (XC) з мільйонами міток, де і точки даних, і мітки описані текстом та зображеннями. Наявні мультимодальні методи — суто вбудовувальні (embedding-only); XC-методи з класифікаторами точніші, але текстові. Потрібні (а) архітектура з достатньо виразними мультимодальними вбудованнями і (б) процедури навчання/виводу з логарифмічною за L складністю (§1).

## 2. Метод
Точка даних X_i і мітка Z_l — «мішки» дескрипторів (кілька зображень + заголовок). Енкодери E_V (ViT-32) та E_T (msmarco-distilbert-base-v4) дають пред-вбудовання; блок self-attention A_S змішує модальності всередині мішка (рання фузія, §2–3); нормована сума дає вектор x̂¹. Чотири модулі (§3): **I** — контрастне пре-навчання енкодерів з жорсткими позитивами/негативами, label-wise, складність O(L) замість Ω(LN); **II** — Augmented Retrieval: над усіма векторами дескрипторів міток плюс центроїдами μ̂_l будується ANNS-структура (HNSW), яка для кожної точки повертає шортліст R_i з ≤100 = O(log L) міток; **III** — перенесення ваг; **IV** — донавчання блоку cross-attention A_C (label-adapted representation x̂^{2,l}) та one-vs-all класифікаторів w_l на шортлісті; фінальний бал s = β·c(класифікатор) + (1−β)·a(ембеддинг), β = 0.7. Гібридизовано: Siamese-вбудовання + ANNS-індекс + крос-модальна/крос-увага + OvA-класифікатори.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| learned-index | none | 1 | label-features | cross-modal-in-domain | inferred |

- **P=learned-index:** індекс ANNS (HNSW) над вивченими у Module I вбудованнями міток і центроїдами шортлістує O(log L) кандидатів, які далі ранжують OvA-класифікатори (Module II, IV; Fig. 7) — та сама схема, що Slice-HNSW/SiameseXML у рубриці; жодного кластерного дерева над мітками немає.
- **G=none:** «the MM-AmazonTitles-300K dataset does not provide a label graph natively» (дод. C, про ECLARE, для якого граф довелося майнити); у Limitations автори називають використання таксономій товарів «an interesting direction» — тобто у MUFIN їх немає.
- **R=1:** шортліст лише скорочує кандидатів (і постачає жорсткі негативи), у цільовій функції структури немає (§3, Module II).
- **W=label-features:** мітки мають кілька зображень і текст; «label-wise training strategy adopted by Module I is sympathetic to rare labels» (§3, Module II); аналіз за 5 бінами популярності (Fig. 4): виграш на популярних мітках «does not come at the cost of performance in rare labels»; варіант MUFIN-(α=1) кращий на хвості (Limitations).
- **M=cross-modal-in-domain:** одна предметна область (товари Amazon / рекламні оголошення↔запити), обидва боки мультимодальні (§1, Table 1: 4.91 зображення на точку).

## 4. Датасети й масштаб
| Колекція | L | N (train) | Тест | Джерело |
|---|---|---|---|---|
| Polyvore-Disjoint | – (лише невідомі мітки на тесті) | 16,995 | 15,145 | Table 1, p. 6 |
| MM-AmazonTitles-300K | 303,296 | 586,781 | 260,536 | Table 1 |
| A2Q-4M (пропрієтарний) | 4,528,191 | 9,618,490 | 3,933,149 | Table 1 |

MM-AmazonTitles-300K: 8.13 міток/точку, 20.41 токенів, 4.91 зображень (Table 1); 20 категорій товарів (§4.1, Category-wise Analysis). A2Q-4M — bid-query задача Microsoft, решта статистик редаговані «‡».
**max_L:** 4,528,191 (A2Q-4M, Table 1, p. 6). В індексі стояло 300000 — виправлено: у статті надруковано L для A2Q-4M.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@5 / N@5 / R@10 / AUC MUFIN | 52.3 / 34.76 / 50.46 / 50.63 / 0.60 | MM-AmazonTitles-300K | Table 2 |
| t_pred MUFIN | 1.32 мс | MM-AmazonTitles-300K | Table 2 |
| P@1 SiameseXML / ECLARE / AttentionXML / Bonsai / MACH / XT | 48.64 / 47.84 / 46.45 / 47.34 / 42.22 / 41.45 | MM-AmazonTitles-300K | Table 2 |
| P@1 CLIP+MUFIN / VisualBert+MUFIN | 40.49 / 49.11 | MM-AmazonTitles-300K | Table 2 |
| P@1 MUFIN vs SiameseXML | 47.56 vs 44.46 | A2Q-4M | §4.1 |
| Навчання A2Q-4M | 48 год, 4×V100 | A2Q-4M | §4 (Hyperparameters), §4.1 |
| Приріст над текстовими XC / над мультимодальними | 3.6–11 % / 3.2–12 % P@1 | MM-AmazonTitles-300K | §4.1 |
| Приріст на 20 категоріях над SiameseXML | 2–6 % | MM-AmazonTitles-300K | §4.1, Fig. 3 |

Складність (§3, дод. A): епоха навчання O(N log L) замість Ω(NL) (розміри шортлістів |S_i|,|T_i| ≤ O(log L)); передбачення O(m·ENC + (m+D)·mD·log L) на точку; 3–4 мс на точку навіть на A2Q-4M.

## 6. Що бере огляд
- **§10 (мультимодальність)**: перша робота, що переносить парадигму «вбудовання + мітко-специфічні класифікатори» у мультимодальний XMC; показує, що embedding-only мультимодальні методи (CLIP, VisualBERT навіть з модулями MUFIN) поступаються гібриду (Table 2). Базова точка, від якої відлічують ViXML (рання фузія).
- **§7.6 / §7.1**: Siamese-енкодери + OvA-класифікатори на ANNS-шортлісті — той самий скелет, що SiameseXML/DECAF, але з крос-увагою «точка↔мітка».
- **§7.8 (складність)**: явна оцінка O(log L) на етапах II–IV і O(L) у Module I — рядок T7.
- **§9 (хвіст)**: аналіз за 5 бінами популярності (Fig. 4) без спеціального механізму; W=label-features.
- **§11.2**: MM-AmazonTitles-300K — базовий мультимодальний бенчмарк (T10); A2Q-4M — приклад пропрієтарного L≈4.5M.
- Таблиці: **T6**, **T7**, **T10**, **T13** (P@1 52.3 у Table 2 = 52.30 у Table 7 ortego2026vixml).

## 7. Цитати ≤15 слів
- «training and inference routines that scale logarithmically in the number of labels» — Abstract.
- «the MM-AmazonTitles-300K dataset does not provide a label graph natively» — дод. C (baseline ECLARE).
- «Incorporating such relational metadata at the scale of millions of products is an interesting direction» — Limitations and Future Work.
- «MUFIN-(α = 1) is better at predicting tail/rare labels correctly» — Limitations and Future Work.

## 8. Розбіжності, застереження, зв'язки
- **max_L:** індекс дав 300000 за анотацією («over 300K products»); Table 1 друкує 4,528,191 міток для A2Q-4M → виправлено на 4,528,191 (набір пропрієтарний, але L надруковано).
- **P:** підказка індексу — «learned-index (ANNS shortlist ...)». Прийнято learned-index, бо шортліст гейтує окрему стадію класифікаторів (як Slice-HNSW у рубриці); чистий MIPS без класифікаторів (ViXML) кодовано none. Якщо огляд вирішить резервувати learned-index лише для індексів, що навчаються end-to-end (ELIAS), запасний код — none, R=1 залишається.
- Доведення відсутності таксономії: (1) для ECLARE граф міток довелося майнити випадковими блуканнями (дод. C); (2) таксономії названо майбутнім напрямом (Limitations).
- Порівняння з CLIP/VisualBERT — не з оригінальними методами, а з їх варіантами, доповненими модулями MUFIN (§4.1); без цих доповнень відрив «could be as high as 30 %» (дод. E).
- Зв'язки: ortego2026vixml (Table 4 — паритетне порівняння late vs early fusion), SiameseXML/DECAF/ECLARE (текстові попередники).
