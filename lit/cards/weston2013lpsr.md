# weston2013lpsr — LPSR: Label Partitioning For Sublinear Ranking

**Бібл.:** Weston J., Makadia A., Yee H. Label Partitioning For Sublinear Ranking. ICML 2013, JMLR W&CP 28, pp. 181–189. DOI: немає · статус: verified (DBLP conf/icml/WestonMY13, індекс)
**Повний текст:** прочитано повністю (анотація, §1–5, Табл. 1–3)

## 1. Проблема, яку розв'язує
Ранжування «дуже великої множини міток, елементів або документів» (Abstract): будь-який label scorer, що оцінює мітки незалежно (SVM, нейромережі, Wsabie), лінійний за |D| і «become impractical when the number of labels goes into the millions» (§1). Мета — «wrapper», який робить готовий лінійний ранжувальник сублінійним на виводі, оптимізуючи саме precision@k; «our method improves testing time, not training time» (§1).

## 2. Метод
Дві компоненти (§3): (i) **input partitioner** g(x) — відображення входу в одну (або кілька) з P частин вхідного простору: хеш, k-means, ієрархічний k-means, KD-дерево; запропоновано «weighted hierarchical partitioner» (k-means лише над прикладами, де базовий ранжувальник уже досягає ℓ(f̂(x_i),y_i) ≥ ρ, ρ=1) і «weighted embedded partitioner» — кластеризація у латентному просторі Φ(x) самого ранжувальника (Wsabie: f(x,y)=xᵀUᵀVy) (§3.1); (ii) **label assignment** — для кожної частини j обирається підмножина L_j ⊆ D із C міток шляхом максимізації релаксованого precision@k: змінні α_i ∈ [0,1] на мітках, штраф за «плутаючі» мітки, що базовий ранжувальник ставить вище релевантних (рівняння 1–10, §3.2), ваги 1/w(R_{t,y}) приглушують приклади з погано ранжованими релевантними мітками; SGD, незалежно й паралельно по частинах (MapReduce), над кандидатами |D̃|=2C (§3.2, «Optimization Considerations»). Вивід: x → p=g(x) → L=∪L_{p_j} → базовий ранжувальник лише на L, |L| ≪ |D| (§3). Гібридизовано: навчене розбиття (k-means/ієрархічне) + вбудовувальний ранжувальник Wsabie; мітки можуть належати кільком частинам — автори самі називають це властивістю методу (§4.1, порівняння з LSH).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| overlapping | learned | 1 | none | image | stated (P, G, R) / inferred (W, M) |
- **P=overlapping** — базове розбиття є розбиттям ВХОДІВ (instance-partition, P частин k-means), але кожній частині незалежно призначається C міток, тож мітка потрапляє у стільки частин, скільки разів її «обере» α; «importance of labels appearing in multiple partitions, which is a feature of our method» (§4.1).
- **G=learned** — і частини (k-means / ієрархічний k-means у латентному просторі Wsabie), і призначення міток (SGD за eq. 9–10) навчаються з даних; таксономія WordNet, з якої взято мітки ImageNet, ніде не використовується — лише як опис походження міток (§4.1).
- **R=1** — структура є індексом швидкості на виводі: базовий ранжувальник навчено заздалегідь і не змінюється («not faster to train», §1); навчається лише індекс (α), який звужує кандидатів до |L| ≪ |D| (§3).
- **W=none** — жодного механізму хвоста; ваги w(R) приглушують «погані» приклади, а не рідкісні мітки; мітки, що не є релевантними в частині, не отримують позитивного градієнта і не призначаються (§3.2).
- **M=image** — ImageNet (гістограми кольору/текстонів → KPCA 1024-d, §4.1); друга задача — рекомендація відео за 2069 тематичними ознаками користувача (§4.2), тобто табличні/рекомендаційні ознаки; текстових експериментів немає.

## 4. Датасети й масштаб
| Колекція | L (|D|) | N | Джерело |
|---|---|---|---|
| ImageNet Spring 2010 (анотація) | 15 589 | ≈9 M зображень (80/10/10 train/val/test) | §4.1 |
| Video recommendation (пропрієтарний) | 1 000 000 («million most popular videos») | «100s of millions» прикладів; 0.5 M val, 1 M test | §4.2 |
**max_L:** 1 000 000 (§4.2: «The million most popular videos are considered as the set D»).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 базового Wsabie (лінійний час) | 8.32 % | ImageNet | §4.1 |
| P@1 / speedup, LP-k-means, P=2048, C=250 | 8.12 % / 6.3× (counting: 7.98 %) | ImageNet | Table 1 |
| P@1 / speedup, k-means, P=512, C=250 | 8.03 % / 21.0× (counting: 7.46 %) | ImageNet | Table 1 |
| P@1 / speedup, k-means, P=512, C=500 | 8.26 % / 15.7× | ImageNet | Table 1 |
| P@1 / speedup, LP-Hier-k-means, P=1024, C=250 | 7.67 % / 61.4× (counting: 6.97 %) | ImageNet | Table 1 |
| k-means у вхідному (не латентному) просторі, P=1024, C=250 | 7.48 % (vs 8.07 %) | ImageNet | §4.1 |
| LSH + spilling (250/500/1000 міток) | 2.10 / 3.27 / 4.32 % | ImageNet | §4.1 |
| R@5: Wsabie vs LPSR (2048/250) | 19.7 % vs 18.3 % | ImageNet | §4.1 |
| P@10 gain / speedup, LP-Hier-k-means, P=10000, C=1000 | +13.0 % / 990× (counting: +5.4 %) | Video rec. | Table 2 |
| P@10 gain / speedup, P=10000, C=10000 | +11.1 % / 99× | Video rec. | Table 2 |
| Онлайн A/B: CTR і тривалість перегляду | ≈ +2 %, статистично значуще | Video rec. (fielded) | §4.2 |

## 6. Що бере огляд
- §5 (еволюція): перший явний гібрид «розбиття + ранжувальник» (2013) із ПЕРЕКРИВНИМ призначенням міток; суперник FastXML (2014); започатковує полюс P=overlapping.
- §7.3 / T6: ⟨overlapping, learned, 1, none, image⟩; hybrid (partition + embedding-ranker); partition_pipeline=true.
- §8.5 / T9: диз'юнктність — ні (для міток; розбиття входів — так, «each input only maps to a single partition, but this is not required», §3.1); механізм перекриття — незалежне призначення C міток кожній частині за оптимізацією P@k (eq. 9–10); джерело подібності — не подібність міток між собою, а РАНЖУВАННЯ базового скорера на прикладах частини (supervised, scorer-aware) + кластеризація входів у латентному просторі Wsabie; задана таксономія — ні (WordNet — лише джерело міток ImageNet, §4.1); критерій балансу — фіксоване C міток на частину (|α|=C, top-C за α), баланс частин входів не контролюється; m — не надруковано; верхня оцінка середньої кратності P·C/|D| ≈ 33 (2048·250/15 589) для ImageNet і ≈ 10 (10 000·1 000/10⁶) для відео — похідна величина, не з тексту; вартість побудови — k-means + P незалежних SGD-задач над 2C кандидатами (MapReduce), «not faster to train»; перебудова — повна; хвіст — не оцінювався; мітки без релевантних прикладів у частині ніколи не призначаються (§3.2).
- §7.8 / T7: вивід = пошук частини (хеш/дерево) + скоринг |L| ≪ |D| міток; прискорення 6–61× (ImageNet), 99–990× (відео).
- §11 / T10: ImageNet-15.6K (image), приватний відео-датасет 1M міток.
- §12 / T12: P@1, P@10 (gain), R@5; онлайн-метрики CTR/watch time як «істинна» ціль (§4.2).

## 7. Цитати ≤15 слів
- «learning an input partition and a label assignment to each partition» (Abstract)
- «our method improves testing time, not training time» (§1)
- «each input only maps to a single partition, but this is not required» (§3.1)
- «importance of labels appearing in multiple partitions, which is a feature of our method» (§4.1)
- «The million most popular videos are considered as the set D» (§4.2)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу M=«text nominal» — не підтверджена: обидва експерименти на зображеннях (ImageNet) і рекомендаційних ознаках; кодую M=image, для T10 позначаю відео-датасет як recsys/tabular.
- Індекс max_L=null; текст дає |D| = 1 M («million most popular videos», §4.2) — беру як max_L (пропрієтарні дані; абсолютні P@10 не оприлюднено, лише відносний приріст, виноска 1).
- P=overlapping vs правило «кластеризація прикладів → P=none»: LPSR кластеризує ВХОДИ, але додає явне перекривне призначення МІТОК частинам — саме друга компонента визначає P; це відрізняє його від FastXML (де лист зберігає розподіл міток, а не оптимізовану підмножину).
- ImageNet тут — це ранжування 15 589 міток із WordNet-ієрархією, яка ІГНОРУЄТЬСЯ (доказ для T9-колонки «задана таксономія — ні»).
- Зв'язки: Wsabie (Weston et al., 2011) — базовий ранжувальник; label embedding trees (Bengio et al., 2010), filter tree, fast ECOC — суміжні сублінійні схеми для класифікації, не ранжування (§2); LSH без spilling значно гірший — аргумент на користь перекриття (§4.1).
- Код: не згадано → code_available=null.
