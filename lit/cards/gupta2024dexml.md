# gupta2024dexml — Dual-Encoders for Extreme Multi-label Classification

**Бібл.:** Gupta N., Devvrit (Khatri D.), Rawat A. S., Bhojanapalli S., Jain P., Dhillon I. S. Dual-Encoders for Extreme Multi-label Classification. ICLR 2024 (poster; OpenReview dNe1T0Ahby). arXiv 2310.10636v2 (17 Mar 2024) · статус: verified (DBLP/OpenReview; текст картки — arXiv v2 = camera-ready)
**Повний текст:** прочитано повністю (lit/text/gupta2024dexml.txt, 125 461 байт, з додатками A–B)

## 1. Проблема, яку розв'язує
Двоенкодери (DE) домінують у відкритому QA, але на XMC «fall significantly short»; SOTA-методи (NGAME, DEXA) «linearly scale the number of learnable parameters with the total number of classes» через per-label класифікатори. Гіпотеза: справа не в архітектурі, а у втраті — «existing multi-label contrastive training losses are not appropriate for training DE models on XMC tasks» (Abstract). XMC вимагає одночасно «memorize» (які запити ведуть до мітки) і «generalize» (на невидимі запити) (§1).

## 2. Метод (механізм)
- **Decoupled softmax.** Модифікація InfoNCE для мультимітковості: для кожного позитиву з знаменника softmax вилучаються ІНШІ позитиви запиту, а всі негативи додаються (§3, Fig. 2), що прибирає зміщення/дисперсію стандартного softmax і дає узгоджений градієнт; емпірично — «much more consistent gradient feedback» (§3).
- **Soft top-k loss.** Диференційований soft top-k оператор над вектором балів + лог-правдоподібність над ним — пряма оптимізація top-k-метрик (§3.x; розподілена реалізація у B.7).
- **Навчання на (майже) повному пулі міток.** МультиGPU + модифікований gradient cache; для важких негативів «we compute the top 100 negative shortlist at regular intervals» (ANCE-стиль) і семплюють m негативів на запит; втрата на ≈B(1+m) документах на батч (§5, Table 3). Ефект пулу: 0 важких негативів → P@1 42.15; 10 (пул ≈ 90K) → 54.01 на LF-AmazonTitles-1.3M (Table 3).
- **Модель.** DistilBERT-енкодер, спільний для запитів і міток (за NGAME); «Label Text ✓ / Label Classifier ✗» (Table 1). Вивід: зовнішній ANN над вбудовуваннями міток — «DE approaches rely on external approximate nearest neighbor search routines» (§6 Discussion).
- **Гібридизація:** немає — чиста DE (один нейронний компонент); ANN — зовнішня процедура виводу, не частина методу. Для огляду — «нульова гіпотеза» проти гібридів.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | label-features | text | stated (P, G, R), inferred (W) |
- **P = none:** ані розбиття міток, ані навченого індексу — вивід через зовнішній ANN над L вбудовуваннями (§6); шортлист top-100 негативів — пристрій видобутку негативів, не структура.
- **G = none:** ніякої структури міток; таксономія не використовується.
- **R = 0:** втрата обчислюється над (майже) повним пулом міток; структура у навчанні відсутня.
- **W = label-features:** єдине подання мітки — вбудовування її тексту (Table 1: Label Text ✓); саме LF-методи «shown improved performance for the settings involving tail labels» (§2). Явного механізму хвоста (propensity/перезважування) немає; PSP@5 до +2.5 % проти SOTA (§5).
- **M = text.**

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| EURLex-4K | 3,801 | 15,449 | Table 6 (Appendix B) |
| LF-AmazonTitles-131K | 131,073 | 294,805 | Table 6 |
| LF-Wikipedia-500K | 501,070 | 1,779,881 | Table 6 |
| LF-AmazonTitles-1.3M | 1,305,265 | 2,248,619 | Table 6 |
**max_L:** 1,305,265 (Table 6, Appendix B).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@5 / PSP@5 (DecoupledSoftmax DEXML) | 85.78 / 50.53 / 58.97 (NGAME 84.01/49.97/57.04; DEXA 84.92/50.52/58.33) | LF-Wikipedia-500K | Table 1 |
| P@1 / P@5 / PSP@5 (SoftTop-5 DEXML) | 82.93 / 51.11 / 59.55 | LF-Wikipedia-500K | Table 1 |
| P@1 / P@5 / PSP@5 (DecoupledSoftmax DEXML) | 58.40 / 45.46 / 36.58 (NGAME 56.75/44.09/35.36; DEXA 56.63/43.90/34.86) | LF-AmazonTitles-1.3M | Table 1 |
| P@1 / P@5 / PSP@5 (SoftTop-5 DEXML) | 54.41 / 43.82 / 32.20 | LF-AmazonTitles-1.3M | Table 1 |
| P@1 (DecoupledSoftmax DEXML) | 86.78 (XR-Transformer×3 88.41; ELIAS 86.88) | EURLex-4K | Table 2 |
| P@1 / PSP@5 (DecoupledSoftmax DEXML) | 42.52 / 47.40 (NGAME 46.01/49.43; DEXA 46.42/49.65) | LF-AmazonTitles-131K | Table 2 |
| P@1 за числом важких негативів 0/1/2/5/10 (batch 8192) | 42.15 / 49.16 / 50.74 / 52.04 / 54.01 | LF-AmazonTitles-1.3M | Table 3 |
| GPU / TT (год) | 2/0.27 · 4/4.2 · 8/37 · 16/66 (A100 40 GB) | EURLex → 1.3M | Table 9 (B.6) |
| Параметри | 20× менше, ніж у SOTA | LF-AmazonTitles-1.3M | Abstract, §5 |

## 6. Що бере огляд
- §5 (еволюція): «чиста DE достатня, якщо виправити втрату» — контрапункт до гібридів DE+OvA (NGAME/DEXA) і до партиційних XR-Transformer/ELIAS.
- §7.6: decoupled softmax і soft top-k як мультимітковий контрастивний рецепт; Table 3 — залежність від розміру пулу негативів (обґрунтування вартості брутфорсу).
- §7.8 / T7: 66 год на 16×A100 (Table 9) — точка відліку для RAEXMC (18×), UniDEC (48 GB), PRIME (1 GPU).
- §9: label-features як імпліцитний механізм хвоста; PSP@5 краще за NGAME/DEXA лише на великих колекціях, гірше на LF-AmazonTitles-131K (Table 2).
- §13: відкриті проблеми з §6 статті — DE без великого пулу негативів; «DE encoder with in-built fast search procedure» (ієрархічні методи як натхнення).
- T6, T7, T10, T13 (звіряння «до 2 % P@1», «20×»).

## 7. Цитати ≤15 слів
- «existing multi-label contrastive training losses are not appropriate for training DE models on XMC tasks» — Abstract.
- «match or outperform SOTA methods by up to 2% at Precision@1» — Abstract.
- «20× smaller in terms of the number of trainable parameters» — Abstract.
- «linearly scale the number of learnable parameters with the total number of classes» — Abstract.
- «we compute the top 100 negative shortlist at regular intervals» — §5 (Table 3 discussion).
- «DE approaches rely on external approximate nearest neighbor search routines» — §6 Discussion.

## 8. Розбіжності, застереження, зв'язки
- Конфлікт підказок W (none у xmc-dense-llm vs label-features ×2) розв'язано на користь label-features (Table 1: Label Text ✓; §2) — inferred, бо явного «tail»-механізму метод не заявляє.
- Table 6 для LF-Wikipedia-500K дає N = 1,779,881 (XMC-repo версія), тоді як NGAME/RAEXMC друкують 1,813,391 — у T10 позначати версію.
- Table 1: результати NGAME/DEXA взяті з їхніх статей; «NGAME DE» (без класифікатора) 77.92/45.82 P@1 — прямий контроль «класифікатор vs втрата».
- P@1 на LF-AmazonTitles-131K істотно нижчий за NGAME (42.52 vs 46.01) — автори пояснюють propensity-aware score fusion NGAME (Table 8 там).
- Код і моделі: «publicly available» (Abstract) — URL у тексті не надруковано.
- Зв'язки: RAEXMC (wang2025raexmc) і UniDEC (kharbanda2025unidec) беруть DEXML за дорогу верхню межу; PRIME (dahiya2025prototypical) — за брутфорс-бейзлайн.
