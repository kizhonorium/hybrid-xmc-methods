# cesabianchi2006incremental — Incremental Algorithms for Hierarchical Classification (H-RLS: онлайн RLS у кожному вузлі заданої таксономії + H-loss)

**Бібл.:** Cesa-Bianchi N., Gentile C., Zaniboni L. Incremental Algorithms for Hierarchical Classification. Journal of Machine Learning Research 7, pp. 31–54, 2006 (submitted 3/05, published 1/06). DOI: немає (JMLR) · статус: verified (JMLR page)
**Повний текст:** прочитано (24 с.: анотація, §1–9, Figure 1–4, Table 1–2; §7 «Analysis» — лише вибірково)

## 1. Проблема, яку розв'язує
Класифікація в ЗАДАНІЙ таксономії (ліс дерев), де дозволені «multiple and/or partial paths» (Abstract, p. 31): екземпляр позначений (можливо порожньою) множиною вузлів, замкненою вгору за предками (§1, p. 32). Потрібні (а) інкрементальний алгоритм для потоків (newsfeeds), (б) функція втрат, яка відображає структуру таксономії, бо існуючі (Dekel 2004, Hofmann 2003, Sun & Lim 2001) «none of these losses works well in our framework where multiple and partial paths are allowed» (§1, p. 32), і (в) теоретичні гарантії (regret) без припущень про розподіл екземплярів.

## 2. Метод
**H-loss** (§3, p. 34): ℓ_H(ŷ,v) = Σ_{i=1..N} {ŷ_i ≠ v_i ∧ ŷ_j = v_j, j ∈ ANC(i)} — на кожному кореневому шляху штрафується лише ПЕРШИЙ (найвищий) помилковий вузол, усе піддерево відкидається; ℓ_0/1 ≤ ℓ_H ≤ ℓ_Δ (симетрична різниця). Lemma 1: G-truncation прогнозу (обнулення вузлів без повного шляху предків) ніколи не збільшує H-loss ⇒ без втрати загальності прогнози узгоджені з таксономією. Remark 5 (p. 41): узагальнення з вартостями c_i > 0 на вузол; «would involve changes neither in our learning algorithm nor in our reference predictor». **H-RLS** (§4, Figure 3, pp. 35–36): у кожному вузлі i — лінійно-пороговий регуляризований МНК-оцінювач w_{i,t} (eq. 1), який «is only trained on the examples that are positive for its parent node» (p. 36); вивід — top-down: ŷ_i = {w_i^T x ≥ 0}, якщо i корінь або ŷ_PAR(i) = 1, інакше 0 (eq. 15, p. 46). Модель міток (§5): f_G(v|x) = Π_i P(V_i = v_i | V_PAR(i), x) з P(V_i=1 | V_PAR(i)=0, x) = 0 (eq. 2–3, p. 37) і лінійним шумом. Головний результат (Theorem 2, §7): кумулятивний regret за H-loss відносно еталонного класифікатора з істинними параметрами — O(log T), причому «the deeper is node i within the taxonomy the smaller is the contribution to the overall regret» (p. 40). Експерименти — SH-RLS (розріджений варіант з margin-умовою √(5 ln t / N_{i,t}), бо пам'ять H-RLS «grows linearly with training time», p. 45) проти PERC/H-PERC, S-RLS, SVM/H-SVM. Гібридизації немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 2 | none | text | stated (G, M) / inferred (P, R, W) |
- **P=none** — простір міток не розбивається; один класифікатор на кожен з N вузлів заданої таксономії (§4, p. 35).
- **G=given-taxonomy** — «classifying data in a given taxonomy» (Abstract); RCV1-теми (ліс із 4 дерев, 101 вузол) і піддерево MeSH N05.715 OHSUMED (§8, p. 45).
- **R=2** (не 3): структура входить у НАВЧАННЯ як жорстка факторизація — умовне тренування вузла лише на батьківсько-позитивних прикладах (p. 36), ланцюгова модель f_G = Π P(V_i | V_PAR(i), x) (eq. 3) і top-down вивід (eq. 15). H-loss — ціль АНАЛІЗУ та ОЦІНЮВАННЯ, а не доданок навчальної втрати: вузли мінімізують квадратичну втрату; автори прямо: «The first open question is the derivation of a hierarchical algorithm especially designed to minimize the H-loss» (§9, p. 49), а еталонний предиктор «is not Bayes optimal» для H-loss (Remark 5, p. 41). Отже R=3 було б помилкою: явного структурно-зваженого доданка у навчанні немає. Індексна підказка R=2 — підтверджена.
- **W=none** — жодного зважування/пропенсіті; c_i у Remark 5 — вартості вузлів для ОЦІНКИ, не для хвоста, і в експериментах c_i = 1 («uniform H-loss», Table 1).
- **M=text** — RCV1 newswire, OHSUMED medical abstracts (§8, p. 45).

## 4. Датасети й масштаб
| Колекція | L (вузлів) | N | Глибина | Джерело |
|---|---|---|---|---|
| RCV1 (перші 100 000 історій) | 101 (ліс із 4 дерев) | 100 000; 5 груп по 20 000, train/test = сусідні пари | найдовший шлях 3; розподіл вузлів за глибиною {0.04, 0.53, 0.42, 0.01}; 1.5 шляху/екземпляр | §8, p. 45 |
| OHSUMED, піддерево «Quality of Health Care» (MeSH N05.715), DAG-вузли вилучено | 94 | 55 503 (train 40 000 / test 15 503) | 4; {0.26, 0.37, 0.22, 0.12, 0.03}; 1.53 шляху/екземпляр | §8, p. 45 |
**max_L:** 101 (§8, p. 45: «contains 101 nodes organized in a forest of 4 trees»; L_unit: all-nodes — мітки = усі вузли, включно з внутрішніми).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| zero-one / uniform H-loss / Δ-loss, SH-RLS (1 епоха) | 0.456 / 0.743 / 1.086 | RCV1 | Table 1, p. 46 |
| zero-one / uniform H-loss / Δ-loss, H-SVM (batch) | 0.440 / 0.712 / 1.050 | RCV1 | Table 1, p. 46 |
| zero-one / uniform H-loss / Δ-loss, flat SVM | 0.482 / 0.790 / 1.173 | RCV1 | Table 1, p. 46 |
| zero-one / uniform H-loss / Δ-loss, SH-RLS | 0.769 / 1.200 / 1.957 | OHSUMED | Table 1, p. 46 |
| zero-one / uniform H-loss / Δ-loss, H-SVM | 0.759 / 1.170 / 1.910 | OHSUMED | Table 1, p. 46 |
| zero-one / uniform H-loss / Δ-loss, H-PERC | 0.655 / 1.224 / 1.861 | RCV1 | Table 1, p. 46 |
| Regret bound H-RLS за H-loss | O(log T) кумулятивно; внесок вузла спадає з глибиною | — | Theorem 2, §7, p. 40 |
| Пам'ять H-RLS | лінійна у часі навчання (зберігає всі екземпляри S_{i,t}) → SH-RLS | — | §8, p. 45 |
Table 2 / Figure 4 (pp. 47–48): розподіл FP/FN-помилок H-loss за рівнями — SH-RLS і H-SVM мають майже однакові профілі.

## 6. Що бере огляд
- **§8.1 / §8.2:** канонічний «локальний класифікатор на вузол» з top-down виводом і умовним тренуванням (у термінах Silla — LCN з політикою «siblings»/parent-positive + top-down); теоретичний вигляд ієрархії як жорсткого обмеження з regret-гарантією, де глибші вузли важать менше. Масштаб — 10² вузлів: нижня межа осі масштабу для T6.
- **§8.4 / T8:** H-loss — джерело штрафу: найвищий помилковий вузол на шляху (структурне відсікання піддерева); d_T — ні (не відстань, а позиція); n_l — ні; multi-label (multiple + partial paths) ✔; лише дерева («the H-loss is defined for trees only», p. 45 — OHSUMED-DAG урізали); у partition-конвеєрі — ні; модальність текст; метрика приросту — H-loss/zero-one/Δ; але ВАЖЛИВО для T8: H-loss тут НЕ є навчальною втратою (лише оцінка + regret-аналіз) — у T8 позначити як «loss-as-metric», з відкритою задачею мінімізації (§9).
- **§12 / T12:** H-loss: припущення — дерево (не DAG), мультимітковість із частковими шляхами, консистентність прогнозу (Lemma 1); metric_sees — структура (позиція/глибина помилки), рідкісність — ні; ризик тавтології з ієрархічною втратою — семантика H-loss («after a mistake the subtree is discarded») збігається з семантикою top-down виводу, тож метрика структурно сприяє top-down/LCN-методам, хоча в навчанні прямо не оптимізується. Silla 2011 (p. 27): H-loss «cannot cope with DAGs».
- **§7.8 / T7:** пам'ять H-RLS O(t·d) на вузол → розріджений SH-RLS; складність виводу — лише вузли на активних шляхах (top-down).

## 7. Цитати ≤15 слів
- «no loss should be charged for any additional mistake occurring in the subtree» (Abstract, p. 31)
- «the classifier at node i is only trained on the examples that are positive» (§4, p. 36)
- «the deeper is node i within the taxonomy the smaller is the contribution» (§7, p. 40)
- «since the H-loss is defined for trees only» (§8, p. 45)
- «derivation of a hierarchical algorithm especially designed to minimize the H-loss» (§9, p. 49)

## 8. Розбіжності, застереження, зв'язки
- Індекс: max_L=101 (RCV1) — підтверджено; одиниця — всі вузли лісу (внутрішні + листки), не лише листки; OHSUMED — 94 класи після вилучення DAG-вузлів.
- Індексна підказка ⟨none, given-taxonomy, 2, none, text⟩ — прийнята повністю; питання пакета «R=3?» — НІ: H-loss не входить у навчальну ціль (Remark 5, §9), структура діє через умовне тренування й факторизацію (R=2).
- Індексний абстракт каже «proves regret-style bounds under a linear label-noise model» — точно: Theorem 2 при eq. (2)–(3) і лінійному шумі (§5); в експериментах регрет не вимірюється — використано train/test-протокол (p. 45).
- Ознаки: RCV1 — BoW-векторизація XRCE (проєкт KerMIT); OHSUMED — log(1+TF)·log(IDF), слова ≥3 входжень; усі x нормовані до ‖x‖=1.
- C для SVM «chosen in hindsight… with no cross-validation» (fn. 2, p. 46) — базові лінії SVM оптимістичні.
- Код — не згадано (code_available=false).
- Зв'язки: silla2011survey (класифікує як LCN; H-loss tree-only), kiritchenko2006learning (hP/hR/hF — альтернатива, працює для DAG), kosmopoulos2015evaluation (уніфікований погляд; H-loss як pair/set-based?), dekel2004large (tree-distance loss, single-path), costa2007review (огляд мір). Наступники ідеї «умовне тренування на батьківсько-позитивних» — PLT (Jasinska 2016) з ймовірнісною факторизацією.
