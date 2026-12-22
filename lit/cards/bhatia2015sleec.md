# bhatia2015sleec — Sparse Local Embeddings for Extreme Multi-label Classification (SLEEC)

**Бібл.:** Bhatia K., Jain H., Kar P., Varma M., Jain P. Sparse Local Embeddings for Extreme Multi-label Classification. NIPS 2015, pp. 730–738 · статус: verified (DBLP conf/nips/BhatiaJKVJ15)
**Повний текст:** прочитано повністю основний текст (анотація, §1–5, Алгоритми 1–3, Табл. 1, Fig. 1–2); додаток (Табл. 2–6, доведення) у файлі відсутній

## 1. Проблема, яку розв'язує
Методи вбудовування міток (CS, LEML, WSABIE…) спираються на низький ранг матриці міток Y, але на WikiLSHTC навіть 500-вимірний підпростір лишає 90 % помилки апроксимації (Fig. 1a) — через сотні тисяч «хвостових» міток, що трапляються ≤5 разів (~300K міток у <5 документів, Fig. 1b). Крім того, LEML повільний: ~12 год навчання і ~300 ms на точку виводу на WikiLSHTC (§1). Ієрархії міток могли б допомогти, але «such hierarchies are unavailable in many applications» (§1).

## 2. Метод
SLEEC відкидає глобальний низький ранг: замість збереження всіх відстаней воно вчить вбудовування z_i = V x_i, що зберігають відстані **лише до найближчих векторів міток** (kNN-граф у просторі міток, Ω), через SVP-подібну оптимізацію (Алгоритм 2–3; узагальнювальна оцінка — Теорема 1). Вивід — kNN у просторі вбудовувань: y = Σ_{i: Vx_i∈kNN(Vx)} y_i, бо kNN «outperforms discriminative methods in acutely low training data regimes» (хвіст). Для швидкості **тренувальні точки** кластеризуються k-means на C=⌊N/6000⌋ кластерів; у кожному — власне локальне вбудовування (dim 50 великі / 100 малі), kNN — лише всередині кластера тестової точки (Алгоритм 1, крок 1: «Partition X into Q1..QC using k-means»). Нестабільність кластеризації у високих вимірах компенсується ансамблем із 15 навчених на різних випадкових кластеризаціях (§3, Табл. 4). Гібридизовано: вивчене розбиття прикладів + локальні вбудовування + kNN-декодування.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | learned | 1 | none | text | stated |
- **P=none (instance-partition)** — розбивається простір **прикладів** (k-means над X), не міток; кожна мітка може з'являтися в багатьох кластерах; за рубрикою кластеризація прикладів кодується як P=none з поміткою instance-partition.
- **G=learned** — структура (k-means-кластери прикладів; kNN-граф Ω над векторами міток) вивчається з даних; зовнішня таксономія не використовується («hierarchies are unavailable», §1).
- **R=1** — заявлена роль кластеризації — «Clustering based speedup» (§1): kNN лише в кластері тестової точки; побічно розбиття жорстко маршрутизує точку до одного локального вбудовування (елемент R=2), але автори мотивують це швидкістю, а не якістю: «the clustering trick does not [hurt accuracy]» (§1), Fig. 1c.
- **W=none** — хвіст обробляється архітектурно (kNN-декодування + збереження лише найближчих сусідів), без перезважування/пропенсіті/аугментації/ознак міток/трансферу — жоден клас W не підходить; помітка «tail-by-design».
- **M=text** — великі колекції текстові (Wikipedia, Amazon, Delicious, Ads); серед малих — MediaMill (відео-ознаки), BibTeX.

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| Ads1M (пропрієтарний) | 1M | — | §5 «Data sets»; Табл. 1a («Ads-1m») |
| Amazon | 670K | — | §5 «Data sets» |
| WikiLSHTC | 320K (текст) / 325K (підпис Fig. 2: L=325K, d=1.61M, n=1.77M) | 1.77M | §5; Fig. 2 |
| DeliciousLarge | 200K | — | §5 |
| Wiki10 | 30K (Fig. 2: L=30K, d=101K, n=14K) | 14K | §5; Fig. 2 |
| BibTeX, MediaMill, Delicious, EURLex | малі; статистики в Табл. 2 додатка (відсутній у файлі) | — | §5 |
**max_L:** 1,000,000 (Ads1M, «1M labels», §5 «Data sets»; анотація: «data sets with a million labels»); пропрієтарний.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 SLEEC / LEML / FastXML / LPSR-NB | 55.57 / 19.82 / 49.35 / 27.43 | WikiLSHTC | Табл. 1a |
| P@1 SLEEC / LEML / FastXML / LPSR-NB | 35.05 / 8.13 / 33.36 / 28.65 | Amazon | Табл. 1a |
| P@1 SLEEC / LEML / FastXML / LPSR-NB | 21.84 / – / 23.11 / 17.08 (FastXML вище) | Ads-1m | Табл. 1a |
| P@1 SLEEC / LEML / FastXML | 47.03 / 40.30 / 42.81 | Delicious-Large | Табл. 1a |
| P@1 SLEEC / LEML / FastXML | 85.54 / 73.50 / 82.56 | Wiki10 | Табл. 1a |
| P@1 SLEEC / LEML / FastXML / WSABIE / OneVsAll | 80.17 / 61.28 / 68.69 / 70.87 / 74.96 | EurLEX | Табл. 1b |
| P@1 SLEEC / FastXML | 68.42 / 69.44; 65.57 / 63.73; 87.09 / 84.24 | Delicious; BibTex; MediaMill | Табл. 1b |
| Навчання | 1 learner: 4 год/1 ядро (WikiLSHTC); 2 learners: 8 год ≈ FastXML 50 дерев 7 год; Ads1M: 6 год/learner | — | §5 |
| Вивід на точку | SLEEC 8 ms vs LEML 279 ms vs FastXML 0.5 ms | WikiLSHTC | §5 |
| Апроксимація Y при L̂=500 | 90 % помилки (глобальний SVD) | WikiLSHTC | Fig. 1a, §1 |
| Гіперпараметри | C=⌊N/6000⌋, dim 50/100, 15 learners | — | §5 |

## 6. Що бере огляд
- §7.2 (T6): ⟨none(instance-partition), learned, 1, none, text⟩, hybrid = розбиття прикладів + вбудовування + kNN; теза: перший визнаний гібрид «розбиття + вбудовування», який зламав глобальний low-rank.
- §7.3 / §5: генеалогія гібридів — SLEEC (2015, кластери прикладів) → Parabel (2018, кластери міток) → Slice (2019, ANN); §8.5 (T9, довідково): розбиття над прикладами, k-means, диз'юнктне, без таксономії, без контролю балансу, ансамбль 15 — вартість лінійна.
- §9 (хвіст): аргумент «хвіст ⇒ low-rank порушено» з числами (300K міток у <5 документів; 90 % помилки), kNN як засіб для малих вибірок; T13: ці ж числа передруковує DiSMEC.
- §7.8 (T7): за ітерацію O(nL̂² + nL̂n̄) — лінійно в n (§2.2); навчання 4 год/learner, вивід 8 ms (§5).
- §8.1: явна відмова від ієрархій («unavailable in many applications») — приклад позиції «ієрархія недоступна» у 2015.

## 7. Цитати ≤15 слів
- «learning embeddings which preserve pairwise distances between only the nearest label vectors» (Abstract)
- «kNN outperforms discriminative methods in acutely low training data regimes» (§1)
- «such hierarchies are unavailable in many applications» (§1)
- «even with a 500-dimensional subspace the label matrix still has 90% approximation error» (§1)

## 8. Розбіжності, застереження, зв'язки
- **Конфлікт з індекс-підказкою:** підказка P=disjoint; текст (Алгоритм 1, крок 1; §1 «clusters the training data into C clusters») — розбиття над **прикладами**, тож за рубрикою P=none + instance-partition. G=learned, R=1 підтверджено.
- L для WikiLSHTC надруковано двічі: «320K» (§5) і «L=325K» (підпис Fig. 2) — узгодити з DiSMEC (325,056) → T13.
- Табл. 2 додатка (статистики), Табл. 3 (малі дані), Табл. 5–6 (метрики) — у файлі відсутні; N для великих колекцій відомі лише з підписів Fig. 2.
- На Ads1M FastXML точніший за SLEEC (23.11 vs 21.84 P@1) — «перемога над деревами» не універсальна.
- Коду в тексті не вказано (реалізація є в XC Repository, але це не з тексту) → code_available=false.
- Зв'язки: LEML [9], FastXML [15], LPSR [2], WSABIE [13]; DiSMEC (2017) б'є SLEEC на 5 із 7 колекцій (babbar2017dismec Табл. 2); Slice (2019) використовує SLEEC як базу на щільних ознаках (18.77 P@1 на Amazon-670K).
