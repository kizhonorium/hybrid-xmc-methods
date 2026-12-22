# medini2019mach — Extreme Classification in Log Memory using Count-Min Sketch (MACH)

**Бібл.:** Medini T., Huang Q., Wang Y., Mohan V., Shrivastava A. Extreme Classification in Log Memory using Count-Min Sketch: A Case Study of Amazon Search with 50M Products. NeurIPS 2019. arXiv: 1910.13830 · статус: verified (DBLP)
**Повний текст:** прочитано повністю (анотація, §1–4, Табл. 1–2, Додатки: Табл. 5–7)

## 1. Проблема, яку розв'язує
Пам'ять останнього шару зростає як O(Kd): для 50M класів softmax-шар «перевищує 100 мільярдів параметрів (>400 GB)» (анотація); OvA/Parabel не масштабуються на 50M за прийнятний час і пам'ять.

## 2. Метод
MACH (Merged-Average Classifiers via Hashing) хешує K класів у B «мета-класів» (buckets) R незалежними 2-універсальними хеш-функціями hⱼ:[K]→[B] і навчає R незалежних B-класових класифікаторів (логістична регресія або глибока мережа) на Dⱼ={xᵢ, hⱼ(yᵢ)} (§3). Вивід: P(y=i|x) ∝ Σⱼ P^j_{hⱼ(i)}(x) (Theorem 1) — по суті count-min-sketch оцінка; пам'ять O(RBd), R=O(log K) достатньо, щоб усі пари класів були розрізнимі (Theorem 2). Мультиміткове розширення — заміна softmax-CE на бінарну CE (§3). Класи не мають жодних припущень про зв'язки («without any relations, whatsoever, between the classes», §1). Гібридизовано: випадкове перекривне розбиття міток + нейронний енкодер (для Amazon Search — 6.4B-параметрова end-to-end мережа).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| overlapping | none | 4 | none | text | stated (P, G, M) / inferred (R, W) |
- **P=overlapping** — кожна мітка лежить рівно в R комірках (по одній на хеш-функцію); об'єднання R диз'юнктних випадкових розбиттів — перекривне покриття.
- **G=none** — структура випадкова (2-universal hashing), не навчена і не задана.
- **R=4** — R малих класифікаторів навчаються передбачати саме вузли структури (комірки hⱼ(y)); підсумкова оцінка мітки декодується усередненням. Це не індекс швидкості: вивід коштує RBd + KR і торкається всіх K міток (§3). Індекс-підказки давали R=1 — див. §8.
- **W=none** — хвіст не адресується (PSP не звітується).
- **M=text** — ODP, Wiki10-31K, Delicious-200K, Amazon-670K, пошукові запити Amazon; ImageNet-22K (ознаки зображень) — виняток.

## 4. Датасети й масштаб
| Колекція | K (класів/міток) | N (train) | Джерело |
|---|---|---|---|
| ODP (multiclass) | 105,033 | 1,084,404 | Table 5 (Appendix) |
| Fine-grained ImageNet (multiclass) | 21,841 | 12,777,062 | Table 5 |
| Wiki10-31K | 30,938 | 14,146 | Table 5 |
| Delicious-200K | 205,443 | 196,606 | Table 5 |
| Amazon-670K | 670,091 | 490,449 | Table 5 |
| Amazon Search (private) | 49.46 M products | 70.3 M queries | §4.2.1 |
**max_L:** 49,460,000 (§4.2.1: «70.3 M unique queries and 49.46 M products»; заголовок округлює до 50M).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| wRecall@100 MACH (B=20K,R=32) vs Parabel(16 trees) vs DSSM | 0.6541 vs 0.5810 vs 0.441 | Amazon Search 50M | Table 2, §4.2.2 |
| Training time | 34.2 h (MACH) vs 232.4 h (Parabel) vs 316.6 h (DSSM) | Amazon Search 50M | Table 2 |
| Peak memory train/eval | 180/90 GB (MACH) vs 350/426 GB (Parabel) | Amazon Search 50M | Table 2 |
| #Params | 6.4 B | Amazon Search 50M | Table 2 |
| Accuracy | 19.28 % (previous best 9 %) | ODP-105K | §1; Table 1: 15.446 % при (B,R)=(32,25) |
| P@1 MACH vs Parabel vs DisMEC | 0.8544 vs 0.8431 vs 0.8520 | Wiki10-31K | Table 7 (Appendix) |
| P@1 MACH vs Parabel vs DisMEC | 0.4141 vs 0.4489 vs 0.4470 | Amazon-670K | Table 7 |
| P@1 MACH vs Parabel vs DisMEC | 0.4366 vs 0.4697 vs 0.4550 | Delicious-200K | Table 7 |

## 6. Що бере огляд
- §8.5 (T9): полюс «випадкове перекриття»: диз'юнктність — ні (R диз'юнктних хеш-розбиттів, накладених); джерело подібності — жодного (семантика міток ігнорується); задана таксономія — ні («no relations between the classes»); баланс — очікувано рівномірний за універсальним хешуванням, без явного критерію; m = R (кожна мітка рівно у R комірках; R=32 для Amazon/бенчмарків, 25 для ODP); вартість побудови O(1) на мітку, перебудови не потрібно; хвіст — не заявлено.
- §7.8 (T7): пам'ять O(RBd)=O(d log K); вивід RBd + KR; навчання тривіально паралельне («zero communication model parallelism»).
- §6 (T6): ⟨overlapping, none, 4, none, text⟩, hybrid (partition + neural encoder).
- §11 (T10): найбільше L у пакеті (49.46M, приватний датасет).

## 7. Цитати ≤15 слів
- «memory provably scales at O(log K) without any strong assumption on the classes» (Abstract)
- «MACH randomly merges K classes into B random-meta-classes or buckets» (§3)
- «without any relations, whatsoever, between the classes» (§1)
- «The dataset has 70.3 M unique queries and 49.46 M products.» (§4.2.1)

## 8. Розбіжності, застереження, зв'язки
- Індекс-підказки (partition-ann: R=1; xmc-classic: R=1, G «none (random hashing)») — конфлікт лише у формулюванні G; я кодую R=4, бо хеш-комірки є **навчальними цілями та виходом** R класифікаторів, а не індексом, що звужує кандидатів (вивід коштує KR по всіх мітках, §3). Якщо огляд хоче трактувати «комірки» як індекс, R=1 — альтернативне прочитання; вказую обидва.
- Мультиміткові результати (Table 7) — MACH програє Parabel/DisMEC на Amazon-670K і Delicious-200K за P@1; перевага MACH — пам'ять/час на 50M.
- max_L з індексу: 49,460,000 (partition-ann) vs 50,000,000 (xmc-classic, заголовок) — беру число з тексту §4.2.1.
- Прямо порівнює з Parabel: «number of trees in Parabel ... number of repetitions in MACH» (§4.2.1) — корисно для T9-рядка «ансамбль дерев ≈ незалежні хеш-розбиття».
- Код: посилання на репозиторій у тексті не знайдено → code_available=null.


---
**Кодекс-адюдикація 2026-09-07** (docs/codebook-adjudications.md):
- R: 4 → 2 — мета-мітки-бакети = логіка HOMER (R=2); count-min декодування — не 'ціль виводу'