# koloski2026maple — MAPLE: Multi-Path Adaptive Propagation with Level-Aware Embeddings for Hierarchical Multi-Label Image Classification

**Бібл.:** Koloski B., Stoimchev M., Levatić J., Kocev D., Džeroski S. MAPLE: Multi-Path Adaptive Propagation with Level-Aware Embeddings for Hierarchical Multi-Label Image Classification. arXiv:2603.29784 (2026); за колонтитулом — 1st Workshop on Advances in Representation Learning for Earth Observation @ EurIPS 2025 (p. 1) · статус: verified (arXiv; воркшоп не перевірено незалежно)
**Повний текст:** прочитано повністю (локальний pdftotext -layout, arXiv v1; вибірково: анотація, §1–§3, §4, Appendix A.1, Tables 1–5)

## 1. Проблема, яку розв'язує
Ієрархічна мультиміткова класифікація (hierarchical multi-label classification, HMLC) знімків дистанційного зондування, де одне зображення активує кілька гілок таксономії (multi-path): наявні HMLC-методи припускають один шлях, мережеві конструкції важкі, loss-based формулювання «miss long-range dependencies», а розмічених даних мало (§1, p. 1).

## 2. Метод (механізм)
MAPLE (§2, pp. 2–3), задача: за зображенням передбачити ŷ∈{0,1}^{|V|} по всіх вузлах графа міток G=(V,E) (§2.1, p. 2):
1. **Семантична ініціалізація вузлів (§2.2, p. 2).** Для кожного вузла — текстовий опис τ(ℓ), що поєднує назву з батьківськими та дочірніми зв'язками; кодується попередньо навченим sentence transformer ψ, проєктується та L2-нормується: e_ℓ^(0)=norm(W_ψ ψ(τ(ℓ))).
2. **Мульти-токенний ViT (§2.3, p. 2).** ViT-B/16 з M=|V| навчуваними class-токенами (по одному на вузол), доданими до патч-токенів.
3. **Графове уточнення (§2.4, p. 3).** GraphSAGE-подібний message passing по G на L_g шарах із залишковими зв'язками та LayerNorm (Eq. 1): батьки агрегують дітей і навпаки.
4. **Адаптивне злиття (§2.5, p. 3).** Гейт γ_v∈[0,1]^d на вузол: h̃_v = γ_v⊙e_v + (1−γ_v)⊙z (Eq. 2) — баланс візуальних ознак і таксономічного контексту.
5. **Єдина голова і level-aware ціль (§2.6, p. 3).** Вбудовування вузлів усереднюються, конкатенуються з візуальними ознаками, одна лінійна проєкція дає логіти всіх вузлів; логіти розбиваються по рівнях; на рівні t — Cross-Entropy, якщо ціль single-label (‖y_t‖₁=1), інакше BCE; L = (1/L)·Σ_t L_adaptive.
Джерело «штрафу»: порівневий розклад (вибір CE/BCE за кардинальністю рівня, усереднення по рівнях); ієрархія входить переважно через представлення (GCN, текстові описи вузлів), а не через відстань у дереві чи частоту. Модуль жорсткої узгодженості в прочитаному тексті не описано. Гібрид: ViT (neural-encoder) + текстові вбудовування міток (embedding) + GCN по заданій таксономії.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | label-features | cross-modal-in-domain | inferred |
- **P=none:** одна лінійна голова над усіма |V| вузлами (§2.6, p. 3); кандидатів не скорочують; GCN — структурний енкодер, не індекс.
- **G=given-taxonomy:** CORINE Land Cover для RSI, клінічно валідована класифікація для медичних, наявні таксономії для FGVC (Appendix A.1, p. 7).
- **R=3:** ціль — середнє порівневих втрат з вибором CE/BCE на рівень (§2.6, p. 3); структура додатково пропагується GCN (архітектурно). Не обмеження на виводі (R=2) і не індекс (R=1).
- **W=label-features:** текстові описи вузлів (назва + батьки + діти) ініціалізують вбудовування міток; виграш найбільший у few-shot (до +42 % в анотації, p. 1; 4-shot: AID +25.0 %, DFC-15 +6.6 %, MLRSNet +18.5 %, §3, p. 3) — найближчий механізм хвоста, хоча «хвіст» як такий не аналізується.
- **M=cross-modal-in-domain:** одна таксономія; вхід — зображення, семантика міток — текст через sentence transformer.
Додатково: hybrid=true (neural-encoder + embedding; GCN по таксономії); uses_tree_distance=false; uses_given_taxonomy=true; multilabel=true (multi-path); partition_pipeline=false.

## 4. Датасети й масштаб
Table 4 (Appendix A.1, p. 9): |L| на рівнях 1…6 і ℓ (листки).
| Колекція | L (листки) | Рівні | N (train/test) | Джерело |
|---|---|---|---|---|
| AID | 17 | 4/9/15/17 | 3 000 (2 400/600) | Table 4, p. 9 |
| DFC-15 | 8 | 3/7/7/8 | 3 341 (2 672/669) | Table 4, p. 9 |
| MLRSNet | 60 | 7/15/22/60 | 109 151 (87 336/21 815) | Table 4, p. 9 |
| MuRed | 20 | 4/8/17/5 | 2 208 (1 764/444) | Table 4, p. 9 |
| HPA | 28 | 6/28 | 31 072 (24 837/6 235) | Table 4, p. 9 |
| PadChest | 19 | 2/5/9/9/7/2 (6 рівнів) | 121 230 (97 203/24 027) | Table 4, p. 9 |
| Oxford Pets-37 | 37 | 2/37 | 7 349 (3 680/3 669) | Table 4, p. 9 |
| Stanford Cars | 196 | 9/196 | 16 185 (8 144/8 041) | Table 4, p. 9 |
| ETHEC | 561 | 6/21/135/561 | 47 978 (42 929/5 049) | Table 4, p. 9 |
**max_L:** 561 листкових міток (Table 4, p. 9, ETHEC); повний простір вузлів ETHEC = 6+21+135+561 = 723 (сума рівнів Table 4, обчислено). RSI-ієрархії побудовано авторами відображенням листкових міток на номенклатуру CORINE (A.1, p. 7).

## 5. Метрики та ключові числа
Метрика — AUPRC (scikit-learn), середнє по 3 запусках (§3, p. 3); порівневі та листкові значення; відносний Δ до плоского MLC (лише листки).
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Leaf AUPRC, MAPLE vs flat MLC (Δ) | 87.25 vs 84.21 (+3.6 %) | AID | Table 1, p. 4 |
| Leaf AUPRC, MAPLE vs flat MLC (Δ) | 96.71 vs 96.17 (+0.6 %) | MLRSNet | Table 1, p. 4 |
| Leaf AUPRC, MAPLE vs flat (Δ) | 98.71 vs 98.65 (+0.06 %) | DFC-15 | Table 5, p. 12 |
| Leaf AUPRC, MAPLE (SOTA-порівняння з C-HMCNN, HiMulConE, HMI) | 0.872 / 0.987 / 0.967 | AID / DFC-15 / MLRSNet | Table 3, p. 4 |
| Leaf AUPRC, MAPLE* vs flat (Δ) | 14.24 vs 11.68 (+21.92 %) | PadChest | Table 5, p. 12 |
| Leaf AUPRC, MAPLE* vs flat (Δ) | 51.18 vs 44.99 (+13.76 %) | HPA | Table 5, p. 12 |
| Leaf AUPRC, MAPLE* vs flat (Δ) | 86.89 vs 78.72 (+10.38 %) | ETHEC | Table 5, p. 12 |
| Leaf AUPRC, MAPLE* vs flat (Δ) | 93.14 vs 84.54 (+10.17 %) | Stanford Cars | Table 5, p. 12 |
| Few-shot (4-shot) відносний приріст до MLC | +25.0 % / +6.6 % / +18.5 % | AID / DFC-15 / MLRSNet | §3, p. 3 (Table 2, p. 4) |
| Параметричні накладні витрати | 2.6 % (анотація) | — | Abstract, p. 1 |
MAPLE* (семантична ініціалізація) vs MAPLE (випадкова): семантика дає найбільше на ETHEC (86.89 vs 81.31) і PadChest (Table 5, p. 12). Метрика приросту — AUPRC; метрик узгодженості чи відстані в дереві немає.

## 6. Що бере огляд
- **§8.4 (T8):** приклад R=3 у найслабшій формі — «порівневий розклад з вибором CE/BCE»; стовпці T8: джерело штрафу — рівні; d_T — ні; n_l — ні; multi-label (multi-path); max L = 561 (723 вузли); partition — ні; модальність — image + text-label descriptions; колекції — 9 (AID, DFC-15, MLRSNet, MuRed, HPA, PadChest, Pets, Cars, ETHEC); метрика приросту — AUPRC (leaf/per-level).
- **§9:** зв'язок «ієрархія × мало даних»: few-shot приріст як непрямий доказ, що структура + текст міток компенсують брак прикладів (механізм label-features).
- **§10:** текст описів вузлів таксономії як друга модальність; GCN по заданій таксономії як структурний енкодер (порівняти з HGCLIP, [про який згадано у списку літератури]).
- **§7.5/§8.6:** GCN-пропагація по таксономії — «ієрархія в представленні» (імпліцитна роль), окремо від loss-ролі.
- **§6 (T6):** ⟨none, given-taxonomy, 3, label-features, cross-modal-in-domain⟩, hybrid.
- **§13:** L≤10^3; для RSI ієрархії побудовані авторами (ризик «зручної» таксономії).

## 7. Цитати ≤15 слів
- "existing approaches struggle in multi-path settings, where images may activate multiple taxonomic branches" — Abstract, p. 1.
- "we apply Cross-Entropy (CE) loss if the ground-truth vector yt is single-label" — §2.6, p. 3.
- "While gains narrow on massive datasets, consistent improvements across all regimes" — §4, p. 5.

## 8. Розбіжності, застереження, зв'язки
- Підказки індексу збігаються по суті (hier-losses: W=label-features, M=cross-modal-in-domain; multimodal: те саме з поясненнями) — конфлікт лише у формулюванні; залишено label-features / cross-modal-in-domain.
- Накладні витрати: анотація — 2.6 % параметрів; текст Appendix A.6 (p. 13) — «0.7 % additional» (імовірно, різні бази порівняння); беремо число з анотації з поміткою.
- «Level-aware objective» — не зважування за структурою, а вибір типу втрати за кардинальністю рівня; для тези про «структурно-зважену втрату» це НЕ приклад ваг за деревом.
- Ієрархії для RSI/медичних даних сконструйовано авторами (A.1, p. 7) — не «нативні» таксономії; ETHEC/Pets/Cars — наявні.
- Код: репозиторію в тексті не знайдено (лише посилання на pytorch-lightning) → code_available=null.
- Зв'язки: C-HMCNN (giunchiglia2020coherent) — бейзлайн у Table 3; HMCN (wehrmann2018hmcn) цитовано як [6]; li2025hierarchyaware — споріднене використання тексту міток у VLM.

---
## Сайдкар: `lit/cards/koloski2026maple.json`
