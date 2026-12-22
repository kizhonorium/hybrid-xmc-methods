# wang2025raexmc — Retrieval-augmented Encoders for Extreme Multi-label Text Classification (RAE-XMC)

**Бібл.:** Wang Y.-S., Chang W.-C., Jiang J.-Y., Zhang J., Yu H.-F., Vishwanathan S. V. N. Retrieval-augmented Encoders for Extreme Multi-label Text Classification. arXiv 2502.10615v1 (15 Feb 2025), Amazon Search · статус: verified (arXiv API); рецензованого майданчика не знайдено (OpenReview: ICLR 2025 rejected submission) — цитувати як arXiv
**Повний текст:** прочитано повністю (lit/text/wang2025raexmc.txt, 74 449 байт, з додатками A–B)

## 1. Проблема, яку розв'язує
OVA-класифікатори запам'ятовують (head), двоенкодери узагальнюють (tail), а їхнє поєднання (NGAME/DEXA: DE → OvA) — «complex training pipelines»; брутфорс-DE (DEXML) точний, але 132 год на 8×A100 для 1.3M (Table 1). Мета — дати DE здатність запам'ятовувати «without additional trainable parameter» (Abstract).

## 2. Метод (механізм)
- **Пам'ять знань K = (K, V)** (Eq. 3–4): ключі K = [X; Z] ∈ R^{(N+L)×d} — вбудовування навчальних ПРИКЛАДІВ і міток; значення V = [λY; (1−λ)I_L] ∈ [0,1]^{(N+L)×L} — істинні мітки прикладів і одинична матриця для міток. Жодних додаткових параметрів.
- **Вивід** (Eq. 7, Algorithm 1): p̂ = Softmax(qᵀKᵀ/τ)·V, обмежено top-b ключами з ANN (HNSWLib) над N+L ключами; складність O(C(f_θ) + log(N+L) + b log L) (§3.3 Time Complexity). λ = 0 ⇒ звичайний DE-вивід (ANN по мітках); λ = 1 ⇒ чистий kNN по прикладах; λ — регулятор «memorization vs generalization» (Table 4: λ = 0.5 → P@1 58.48 на 1.3M).
- **Навчання** (Eq. 10): контрастивна втрата, де негативи = інші мітки + батчеві приклади Q(y), що не ділять позитивів із запитом; один позитив + m важких негативів на запит (Implementation). Кодувальник — DE-стиль (той самий енкодер для входу й тексту мітки).
- **Гібридизація:** DE (нейронний енкодер) + непараметрична kNN-пам'ять над прикладами й мітками, з'єднана одним ANN-пошуком («a single ANN search on the union of input and label space», §4) — індекс стає носієм знань, а не лише прискорювачем.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 (вторинна 1) | label-features | text | inferred (P, R), stated (W: DE = generalization/tail) |
- **P = none:** мітки не партиціонуються і індекс не навчається; ANN — kNN-індекс над N+L ключами (приклади + мітки), побудований після навчання (Algorithm 1) ⇒ DE+ANN.
- **G = none:** структури міток немає; таксономія не використовується.
- **R = 0:** у навчанні структура відсутня — пам'ять входить лише як пул контрастивних негативів (Eq. 10); вторинно R=1 — на виводі ANN обмежує кандидатів top-b ключами.
- **W = label-features:** узагальнення на хвіст — через DE над текстом міток (Abstract: DE «for better generalization (i.e., the capability of predicting tail labels…)»); пам'ять — механізм HEAD; на хвості за обраного λ RAE-XMC поступається DEXML (xTail F1@5 17.4 vs 20.6 на 1.3M, Table 2).
- **M = text.**

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| LF-AmazonTitles-131K | 131,073 | 294,805 | Table 6 (Appendix A) |
| LF-WikiSeeAlso-320K | 312,330 | 693,082 | Table 6 |
| LF-Wikipedia-500K | 501,070 | 1,813,391 | Table 6 |
| LF-AmazonTitles-1.3M | 1,305,265 | 2,248,619 | Table 6 |
**max_L:** 1,305,265 (Table 6, Appendix A).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@5 / R@100 / TT (год, 8×A100) — RAE-XMC | 58.48 / 47.00 / 66.88 / 7.4 (DEXML‡ 58.43 / 45.48 / 64.26 / 132.0; NGAME DE+OVA 56.75 / 44.09 / – / 97.8) | LF-AmazonTitles-1.3M | Table 1 |
| P@1 / P@5 / R@100 / TT — RAE-XMC | 86.49 / 50.67 / 90.24 / 6.4 (DEXML‡ 85.59 / 50.39 / 90.52 / 37.0; XR-Transformer 81.62, 318.9 год) | LF-Wikipedia-500K | Table 1 |
| P@1 / P@5 / R@100 / TT — RAE-XMC | 48.04 / 23.68 / 79.92 / 0.6 (DEXML‡ 45.76 / 21.75 / 72.87 / 12.8; OAK 48.57) | LF-WikiSeeAlso-320K | Table 1 |
| P@1 / P@5 / R@100 / TT — RAE-XMC | 45.10 / 21.95 / 71.94 / 0.6 (DEXML‡ 42.24 / 20.47 / 68.81 / 2.1; NGAME DE+OVA 46.01) | LF-AmazonTitles-131K | Table 1 |
| Прискорення навчання vs DEXML (та сама точність) | 154× / 20× / 18× | 320K / 500K / 1.3M | §5.2, Fig. 2 |
| Прискорення навчання vs DEXML (повний прогін) | 6× / 18× (37.0→6.4; 132.0→7.4) | 500K / 1.3M | §5.1, Table 1 |
| Macro-F1@5 Head / Torso / Tail / xTail — RAE-XMC vs DEXML | 33.8 / 15.8 / 12.0 / 17.4 vs 28.7 / 15.2 / 13.3 / 20.6; λ→0: 15.9 / 13.4 / 14.2 / 22.0; λ→1: 34.5 / 14.8 / 9.9 / 12.0 | LF-AmazonTitles-1.3M | Table 2 |
| Macro-F1@5 Head / Torso / Tail / xTail — RAE-XMC vs DEXML | 73.8 / 43.0 / 39.5 / 39.1 vs 72.1 / 43.6 / 40.1 / 41.1; λ→0: 60.8 / 49.4 / 44.7 / 43.1 | LF-Wikipedia-500K | Table 2 |
| P@1 за λ = 0 / 0.3 / 0.5 / 0.7 / 1.0 (RAE-XMC prediction) | 49.72 / 57.37 / 58.48 / 58.60 / 53.98 (OvA+kNN: 49.72 / 53.59 / 53.95 / 55.37 / 53.98) | LF-AmazonTitles-1.3M | Table 4 |

## 6. Що бере огляд
- §7.6: DE + непараметрична пам'ять — індекс як носій знань; один ANN-пошук над об'єднаним простором прикладів і міток; λ-інтерполяція.
- §7.7 (retrieval-augmented/LLM-споріднені): kNN-LM/REALM-натхнення, перенесене в XMC (§4 Related Work).
- §7.8 / T7: O(C(f_θ) + log(N+L) + b log L); TT 7.4 год vs 132 год (Table 1); прискорення 6×/18× (повний прогін) і 154×/20×/18× (до паритету, §5.2) — у T7/T13 подавати обидва ряди з адресами.
- §9 (хвіст): Table 2 — пам'ять піднімає head (33.8 vs 28.7), але знижує tail/xTail проти DEXML за обраного λ; λ→0 повертає хвіст (xTail 22.0). «Controllable trade-off between memorization and generalization».
- §13: пам'ять на всьому навчальному наборі — вартість зберігання (N+L)×d ключів; ICLR-відхилення — статус arXiv.
- T6, T7, T10, T13.

## 7. Цитати ≤15 слів
- «equips a DE model with retrieval-augmented capability for efficient memorization without additional trainable parameter» — Abstract.
- «achieves more than 10x speedup on the largest LF-AmazonTitles-1.3M dataset» — Abstract.
- «RAE-XMC has a speedup of 6x and 18x over DEXML» — §5.1.
- «RAE-XMC achieves 154x, 20x and 18x speedup to achieve on par performance of DEXML» — §5.2.
- «controllable trade-off between memorization and generalization» — §5.3.
- «RAE-XMC conducts a single ANN search on the union of input and label space» — §4 Related Work.

## 8. Розбіжності, застереження, зв'язки
- Конфлікт підказок R (partition-ann: 1; xmc-dense-llm: 0) розв'язано як R=0 з вторинною 1: у навчанні жодного індексу/структури, пам'ять — лише пул негативів (Eq. 10); ANN діє на виводі.
- «Понад 10×» (Abstract) = 18× за Table 1 (132.0 → 7.4 год); 6× для 500K; §5.2 «154×/20×/18×» — інша величина (час до паритету з DEXML) — не змішувати у T13.
- DEXML‡ у Table 1 — відтворені авторами з офіційних чекпоінтів (P@1 58.43 vs 58.40 в оригіналі; 85.59 vs 85.78).
- Приріст P@1 на 1.3M (58.48 vs 58.43) статистично незначущий (підпис Table 1); значущі — P@5 і R@100.
- max_L індексу (1,300,000 з абстракту) уточнено: 1,305,265 (Table 6).
- Код: URL у тексті не знайдено (code_available = null).
- Зв'язки: DEXML (базовий DE і верхня межа), NGAME/DEXA (DE+OVA), OAK, OvA+kNN (Wang et al. 2022 — два ANN-пошуки vs один), kNN-LM/REALM.
