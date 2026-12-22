# galke2022progress — Are We Really Making Much Progress in Text Classification? A Comparative Review

**Бібл.:** Galke L., Scherp A., Diera A., Karl F., Lin B. X., Khera B., Meuser T., Singhal T. Are We Really Making Much Progress in Text Classification? A Comparative Review. arXiv 2204.03954 (v1 2022-04-08; читана версія v6 2025-01-19). DOI: — · статус: verified (arXiv API); розширює ACL 2022 «Bag-of-Words vs. Graph vs. Sequence in Text Classification»
**Повний текст:** прочитано повністю (lit/text/galke2022progress.txt, 2402 рядки, v6)

## 1. Проблема, яку розв'язує
Порівняльний огляд-бенчмарк: чи справді нові методи класифікації тексту (графові нейромережі на синтетичних графах, ієрархічні енкодери, LLM із контекстним навчанням) дають прогрес порівняно з простими бейзлайнами та донавченими енкодерами. Об'єднує числа з літератури і власні експерименти за ОДНАКОВИХ протоколів (стандартні спліти, повні набори класів, п'ять запусків) для одноміткової, мультиміткової та ієрархічної класифікації тексту. Головний методологічний висновок: порівняння в літературі нестійкі — бракує сильних бейзлайнів і навіть базового тюнінгу learning rate.

## 2. Метод (методика огляду й експериментів)
- **Осі таксономії (Fig. 1, §2):** сім'ї методів за «сигнатурою» — BoW-based (класичні: LR, SVM, WideMLP; deep BoW: fastText, SWEM), sequence-based (RNN/CNN; малі мовні моделі SLM — BERT, RoBERTa, DeBERTa, ModernBERT; LLM — Llama тощо в ICL; attention-free LM — gMLP/aMLP), graph-based (synthetic text-graph: TextGCN та ін.; hierarchy-based: HiAGM, HGCLR, HBGL, RADAr…); задачі — single-label, multi-label, hierarchical.
- **Область (§2):** методи до січня 2025; «We do not consider extreme multi-label classification» — XMC винесено за межі як таку, що потребує окремих технік і ранжувальних метрик.
- **Протокол (§6):** стандартні спліти; виключено роботи з нестандартними спліта­ми, зменшеною кількістю класів, іншими метриками (§2, список [79, 126, 235] тощо); власні запуски: до 50 епох з early stopping по Macro-F1, 5 запусків; метрики — accuracy (single-label), sample-based F1 (multi-label; «відображає якість анотації кожного документа окремо»), Micro/Macro-F1 (hierarchical).
- **Датасети:** single-label (Table 1): 20ng, R8, R52, ohsumed, MR; multi-label (Table 2, p. 16): R21578, RCV1-V2, EconBiz, GoEmotions, Amazon-531, DBPedia-298, NYT AC; hierarchical (Table 7): WOS, NYT, RCV1-V2 (набори міток збагачено предками до кореня).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| n/a (огляд-бенчмарк) | n/a | n/a | n/a | n/a (текст) | stated |
Не метод. Для T4/T5: осі — сім'я методу × задача; охоплює multi-label і hierarchical (given taxonomy: RCV1-V2, NYT, WOS, Amazon-531, DBPedia-298, EconBiz), XMC явно виключено, хвіст згадано лише як пояснення результату на EconBiz («highly imbalanced (long tail) label distribution», §8.4), модальність — лише текст.

## 4. Датасети й масштаб
| Колекція | Hier. | N | #C (L) | Labels/doc | Джерело |
|---|---|---|---|---|---|
| R21578 | N | 10 788 | 90 | 1.24 ± 0.75 | Table 2, p. 16 |
| RCV1-V2 | Y | 804 414 | 103 | 3.24 ± 1.40 | Table 2 |
| EconBiz | Y | 1 064 634 | 5 661 | 4.36 ± 1.90 | Table 2 |
| GoEmotions | N | 48 837 | 28 | 1.18 ± 0.42 | Table 2 |
| Amazon-531 | Y (3 рівні) | 49 145 | 531 | 2.93 ± 0.26 | Table 2 |
| DBPedia-298 | Y (3 рівні) | 245 832 | 298 | 3.00 ± 0.00 | Table 2 |
| NYT AC | Y | 36 471 | 166 | 7.59 ± 5.61 | Table 2 |
| 20ng / R8 / R52 / ohsumed / MR | — | 18 846 / 7 674 / 9 100 / 7 400 / 10 662 | 20 / 8 / 52 / 23 / 2 | — | Table 1 |
**max_L:** 5 661 — EconBiz (Table 2, p. 16); найбільша колекція за класами й документами.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Sample-F1: TF-IDF WideMLP / BERT-base / BERT-large / HiAGM | 45.38 / 42.08 / 33.62 / OOM (40 GB A100) | EconBiz | Table 6, §7.3 |
| Sample-F1: HBGL / DeBERTa / HiAGM-TP+GCN | 82.01 / 79.95 / 76.57 | NYT | Table 6 |
| Micro/Macro-F1: DeBERTa-base / HBGL / HGCLR / HiAGM-TP+GCN | 86.82/80.85 · 87.36/82.00 · 87.11/81.20 · 85.82/80.28 | WOS | Table 7, p. 24 |
| Micro/Macro-F1: DeBERTa-base / HBGL / HGCLR / HiAGM | 81.21/71.33 · 80.47/70.19 · 78.86/67.96 · 74.97/60.83 | NYT | Table 7 |
| Micro/Macro-F1: DeBERTa-base / HBGL / HGCLR / HiAGM | 87.24/69.66 · 87.23/71.07 · 86.49/68.31 · 83.96/63.35 | RCV1-V2 | Table 7 |
| Розкид BERT у літературі через learning rate | до 13 п.п. accuracy | single-label | §1.4 |
| HiAGM: опубліковано vs власний запуск (Micro/Macro) | 74.97/60.83 vs 74.73/58.44 (NYT); 83.96/63.35 vs 83.95/62.13 (RCV1) | NYT, RCV1-V2 | Table 7 |
| HBGL: опубліковано vs власний запуск | 80.47/70.19 vs 80.01/70.14 (NYT); 87.23/71.07 vs 86.94/70.49 (RCV1) | NYT, RCV1-V2 | Table 7 |
Що бачать метрики (T12): accuracy, sample-F1, Micro-F1 — ні рідкісність, ні d_T; Macro-F1 — рідкісність (рівна вага класів), d_T ні; ієрархічних метрик (hF, d_T) огляд не використовує навіть для HTC.

## 6. Що бере огляд
- **§2 (методика):** правила порівнянності — стандартні спліти, повний набір класів, ≥2 бейзлайни (донавчений трансформер + WideMLP), тюнінг learning rate, звітування дисперсії за 5 запусків; попередження про «everyone's a winner» (Dacrema et al.).
- **§4 (наявні огляди, T4/T5):** огляд покриває single/multi-label/hierarchical текст, 239 джерел (найпізніший рік 2025), XMC явно виключено, хвіст і мультимодальність не є осями — це прогалина, яку закриває наша робота.
- **§12 (оцінювання, T13):** «звіряння чисел»: різниця «опубліковано vs відтворено» для HiAGM/HBGL (Table 7) і 13-п.п. розкид BERT — конкретні приклади нестійкості; вибір sample-F1 vs Micro/Macro-F1 як домовленість.
- **§8.2 (HTC):** висновок, що графовий енкодер ієрархії (HiAGM, HGCLR) не дає переваги над hierarchy-agnostic DeBERTa; HBGL (ієрархія як послідовність шляхів у BERT) — найкраща на NYT; WideMLP найкраща на найбільшій (5 661 класів, довгий хвіст) EconBiz, де HiAGM падає з OOM — аргумент про масштабованість HTC-графових методів.

## 7. Цитати ≤15 слів
- «We do not consider extreme multi-label classification» — §2.
- «up to a 13 points difference in accuracy» — §1.4.
- «the bag-of-words WideMLP is the strongest method for the largest dataset, EconBiz» — §8.4.
- «none of the recently proposed methods that operate on graphs provides a benefit» — §11.
- «future research in text classification should employ at least two baselines» — §11.

## 8. Розбіжності, застереження, зв'язки
- Версія: індекс датує 2022 (v1); читаний текст — v6 (січень 2025) з LLM/ModernBERT/HTC-секціями; для тверджень про LLM та HTC цитувати v6.
- Обмеження авторів (§9): вибір датасетів (EconBiz — лише заголовки з part 10 для навчання), attention-free LM без претренування, можливе забруднення даних у LLM.
- Огляд не подає ієрархічних метрик і не аналізує хвіст окремо; «довгий хвіст» — лише пояснення одного результату (§8.4).
- Код: https://github.com/drndr/multilabel-text-clf; усі датасети публічні, крім NYT.
- Зв'язки: HiAGM (zhou2020), HGCLR (wang2022), HBGL (jiang2022), RADAr; XMC-роботи [73, 74, 205, 219] винесено за межі.

---
## Сайдкар: `lit/cards/galke2022progress.json`
