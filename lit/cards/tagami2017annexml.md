# tagami2017annexml — AnnexML: вбудовування, що відтворює kNN-граф векторів міток у розбиттях даних, + ANN-пошук по вивченому графу

**Бібл.:** Tagami Y. AnnexML: Approximate Nearest Neighbor Search for Extreme Multi-label Classification. KDD 2017, pp. 455–464. DOI: 10.1145/3097983.3097987 · статус: verified (DBLP conf/kdd/Tagami17, Crossref strong)
**Повний текст:** недоступний (немає lit/text/tagami2017annexml.txt і PDF у lit/pdf; картка — з індексу lit/index.json [abstract, description_uk, notes] і з вторинних таблиць у картках chang2020xtransformer, liang2024mhe). Усі значення нижче — попередні, підлягають підтвердженню за повним текстом.

## 1. Проблема, яку розв'язує
Методи вбудовування (SLEEC) точні на хвості, але повільні на виводі: kNN-пошук у просторі вбудовування серед усіх навчальних точок кластера. AnnexML ставить за мету зберегти точність SLEEC при на порядок швидшому виводі — up to 58x faster than SLEEC at equal accuracy (парафраз, не дослівно — index: abstract (OpenAlex paraphrase, not verbatim)) (index: abstract).

## 2. Метод (за анотацією індексу)
«builds a k-nearest-neighbour graph over label vectors, learns embeddings that reproduce it (within data partitions), and predicts by approximate nearest-neighbour search over the learned graph» (index: abstract). Тобто: (1) навчальні точки розбиваються на групи («data partitions» — розбиття ПРИКЛАДІВ, не міток; index: notes: «learned data partitions … from prior knowledge — confirm in full text»); (2) у кожній групі будується kNN-граф над векторами міток y_i навчальних точок і навчається лінійне вбудовування, яке відтворює цей граф; (3) на виводі — наближений пошук найближчих сусідів (ANN) по вивченому графу, мітки беруться з сусідів. Гібрид у сенсі рубрики: розбиття (прикладів) + вбудовування + явно побудований графовий ANN-індекс — «прямий попередник щільно-пошукових (ANN/HNSW) архітектур XMC — Slice і двоенкодерів» (index: description_uk).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | none | text | inferred (лише анотація) |
- **P=none** — розбиття здійснюється над ТОЧКАМИ ДАНИХ («within data partitions», abstract), а не над простором міток; за рубрикою кластеризація прикладів → P=none, «instance-partition». Підказка індексу (disjoint) — див. §8.
- **G=none** — жодної структури над мітками; kNN-граф будується над векторами міток ПРИКЛАДІВ (тобто над прикладами, представленими їхніми множинами міток) — це структура над прикладами.
- **R=0** — структура над мітками в навчанні відсутня; графовий індекс над вбудованими прикладами прискорює вивід (аналог R=1, але для прикладів, не міток) — рубрика кодує instance-side структури як R=0.
- **W=none** — механізмів для хвоста не заявлено; вбудовування kNN-типу успадковує SLEEC-властивість «пам'яті» рідкісних міток, але це не явний механізм.
- **M=text** — стандартні текстові XMC-колекції (за вторинними таблицями: Eurlex, Wiki10, AmazonCat, Wiki-500K, Amazon-670K, Amazon-3M).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| Eurlex-4K, Wiki10-31K, AmazonCat-13K, Wiki-500K | — | — | результати AnnexML наведені у chang2020xtransformer, Table 3, p. 7 (числа з AttentionXML [32, Table 3]) |
| Amazon-670K, Amazon-3M | 670 091 / 2 812 281 (за liang2024mhe, Table 11, p. 20) | — | результати AnnexML наведені у liang2024mhe, Table 2, p. 8 |
**max_L:** null (у власному тексті не перевірено). Вторинно: результати AnnexML на Amazon-3M (L = 2 812 281) у liang2024mhe Table 2, p. 8 — походження чисел (сама стаття чи перезапуск AttentionXML) не встановлено.

## 5. Метрики та ключові числа (усі — вторинні)
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@3 / P@5, AnnexML | 79.66 / 64.94 / 53.52 | Eurlex-4K | chang2020xtransformer, Table 3, p. 7 |
| P@1 / P@3 / P@5, AnnexML | 86.46 / 74.28 / 64.20 | Wiki10-31K | chang2020xtransformer, Table 3, p. 7 |
| P@1 / P@3 / P@5, AnnexML | 93.54 / 78.36 / 63.30 | AmazonCat-13K | chang2020xtransformer, Table 3, p. 7 |
| P@1 / P@3 / P@5, AnnexML (Parabel 68.70 / 49.57 / 38.64) | 64.22 / 43.15 / 32.79 | Wiki-500K | chang2020xtransformer, Table 3, p. 7 |
| P@1 / P@3 / P@5, AnnexML (Parabel 44.91 / 39.77 / 35.98) | 42.09 / 36.61 / 32.75 | Amazon-670K | liang2024mhe, Table 2, p. 8 |
| P@1 / P@3 / P@5, AnnexML (Parabel 42.20 / 39.28 / 37.24) | 49.30 / 45.55 / 43.11 | Amazon-3M | liang2024mhe, Table 2, p. 8 |
| Прискорення виводу vs SLEEC | до 58× | — | index: abstract |

## 6. Що бере огляд
- §5 (еволюція): 2017 — доведення лінії SLEEC до ANN-пошуку; місток від «вбудовування + kNN» до «двоенкодер + ANN-індекс» (Slice 2019, SiameseXML 2021, NGAME 2023).
- §7.2 / §7.3 / T6: ⟨none, none, 0, none, text⟩ + instance-partition; hybrid=true {partition (instance), embedding, ann}; partition_pipeline=false (розбиття прикладів).
- §7.8 / T7: вивід — ANN по графу замість повного kNN (58× vs SLEEC, abstract); формул складності без тексту немає.
- §11 / T10: колекції — лише за вторинними таблицями.
- §12 / T12: P@k (вторинно); власні метрики статті не перевірено.

## 7. Цитати ≤15 слів
- up to 58x faster than SLEEC at equal accuracy (парафраз, не дослівно — index: abstract (OpenAlex paraphrase, not verbatim)) (index: abstract — переказ OpenAlex, не дослівна цитата статті)

## 8. Розбіжності, застереження, зв'язки
- **Конфлікт з підказкою індексу ⟨disjoint, learned, 1⟩:** анотація прямо каже «within data partitions» — розбиття прикладів, а не міток; за рубрикою це P=none, G=none, R=0 з міткою instance-partition. Індексні notes самі вимагають «confirm in full text». Кодування ПОПЕРЕДНЄ: якщо повний текст покаже, що граф/розбиття будується над МІТКАМИ, перекодувати на ⟨disjoint/learned-index, learned, 1⟩.
- Індекс axes: hybrid, scale — hybrid підтверджено за рубрикою (partition + embedding + ANN-index як названий компонент).
- max_L: індекс null; вторинні таблиці приписують AnnexML результати на Amazon-3M — не беру як max_L без первинної адреси.
- Числа AnnexML у чужих таблицях походять з AttentionXML [32, Table 3] (chang2020xtransformer, p. 6) — для T13.
- Код: не перевірено (у Yahoo Japan репозиторії — за пам'яттю; без адреси) → code_available=null.
- Зв'язки: bhatia2015sleec (базова лінія), jain2019slice (ANN над мітками — наступний крок), dahiya2021siamesexml / dahiya2023ngame (двоенкодери + ANN).
