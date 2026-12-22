# gross2025crossplatform — Крос-платформна категоризація товарів: мультимодальна ієрархічна класифікація (RoBERTa/ViT/CLIP + злиття) з динамічним маскуванням і самонаглядовою рекатегоризацією

**Бібл.:** Gross L., Walter R., Zoppi N., Justus A., Gambetti A., Han Q., Kaiser M. Cross-Platform E-Commerce Product Categorization and Recategorization: A Multimodal Hierarchical Classification Approach. IEEE BigData 2025, pp. 2549–2554. DOI: 10.1109/BigData66926.2025.11402414 · arXiv: 2508.20013 · статус: verified (DBLP + arXiv)
**Повний текст:** прочитано повністю (arXiv v2, 9 Nov 2025: анотація, §I–VII, Табл. I–III; адреси — за секціями/таблицями, сторінки в pdftotext не нумеровані)

## 1. Проблема, яку розв'язує
Індустріальна категоризація модних товарів із 40 платформ: гетерогенність платформ (різна глибина й гранулярність власних таксономій, breadcrumbs), структурні обмеження Google Product Taxonomy («Shoes» — 2 рівні, «Clothing» — 5, Fig. 1, §I), «skewed product distributions hinder robust training for long-tail categories» (§I), шумні тексти (заголовки 2–255 символів, §III-A). Потрібні таксономічно узгоджені прогнози й перенос на невидимі платформи без перенавчання (§V-D).

## 2. Метод
Три екстрактори ознак: RoBERTa (заголовок + бренд), ViT-B/16 (зображення), CLIP (спільний простір, паралельні енкодери) (§IV-A). Стратегії злиття: early (конкатенація), late (MLP-трансформація перед конкатенацією), attention-based (крос-увага) (§IV-B). Ієрархічний класифікатор (§IV-C): один softmax на перший рівень; на кожному наступному рівні вхід = ознаки ⊕ прогноз батьківського рівня; **динамічне маскування** [13] — «a binary mask zeros out non-child categories in the Softmax layer of the next level», тож усі шляхи таксономічно валідні; навчання — Adam, categorical cross-entropy порівнево, стратифіковане розбиття. Окремий конвеєр **рекатегоризації** (§IV-D): SimCLR-ембединги → фільтрація за чистотою → UMAP → агломеративна каскадна кластеризація «Shoes» → 7 нових підкатегорій на 2 додаткових рівнях → перенавчання класифікатора. Розгортання (§VI): двоетапний вивід — RoBERTa для всіх товарів щотижня, низьковпевнені — до RoBERTa+ViT на GPU. Не гібрид у сенсі рубрики: нейронні енкодери + задана таксономія як top-down структура; кластеризація діє над ПРИКЛАДАМИ для створення нових міток, а не як індекс над мітками.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 2 | none | cross-modal-in-domain | inferred (P, R, W) / stated (G, M) |
- **P=none** — простір міток не розбивається; порівневі softmax по всій таксономії (§IV-C).
- **G=given-taxonomy** — Google Product Taxonomy, усі товари збагачено її категоріями (§III); нові підкатегорії з рекатегоризації додаються до тієї самої таксономії (§IV-D).
- **R=2** — жорстке обмеження: маска батьківського прогнозу занулює нащадків-нечленів у softmax наступного рівня, прогноз батька конкатенується у вхід (top-down / path-consistency, §IV-C). Збігається з підказкою індексу.
- **W=none** — жодного зважування/схильностей; дисбаланс лише вимірюється (Macro F1 vs Weighted F1, §IV-E) і констатується (§III-A); рекатегоризація змінює ТАКСОНОМІЮ, а не вагу рідкісних міток.
- **M=cross-modal-in-domain** — текст + зображення при ОДНІЙ таксономії (Google Product Taxonomy). Крос-платформний експеримент (навчання на Zalando → 39 платформ, Table III) — зсув ДЖЕРЕЛА ВХІДНИХ ДАНИХ, а не перенос структури між таксономіями: усі платформи розмічено тією самою таксономією (§III), тому за рубрикою це НЕ cross-domain.

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| EURWEB fashion (приватний; 40 платформ; Google Product Taxonomy, гілка «Apparel & Accessories») | 8 категорій на рівні 2; 56 на рівні 3; рівні 4–5 — кількість не надрукована | 271 700 | §III, §III-A |
**max_L:** 56 (§III-A, «17 of the 56 Level 3 subcategories»; L_unit: вузли одного рівня; класифікатор оцінюється до рівня 4 (Table II), але кількість категорій рівня 4 не надрукована → справжнє L ≥ 56, нижня межа). Глибина: до 5 рівнів, середня 3; 67,3 % товарів розмічено до рівня 3, < 7 % — до рівня 5 (§III-A). Дисбаланс: «Shoes» + «Clothing» = 84,28 % товарів, «Shoe Accessories» < 0,1 % (§III-A); частка міток із <5 прикладами не надрукована.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Плоска класифікація, Accuracy / Weighted F1: RoBERTa; ViT | 95,10 / 94,66 %; 86,69 / 86,09 % | EURWEB | Table I, §IV-B |
| hF1: CLIP Late-Fusion (найкращий) | 98,59 % | EURWEB | Table II, §V-A |
| Macro F1, CLIP Late-Fusion: рівні 2 / 3 / 4 | 99,32 / 98,31 / 98,23 % | EURWEB | Table II, §V-A |
| hF1: CLIP Early / CLIP Attention | 97,70 / 96,36 % | EURWEB | Table II |
| hF1: RoBERTa&ViT Early / Late / Attention | 90,85 / 95,54 / 90,66 % | EURWEB | Table II |
| hF1: RoBERTa-only / ViT-only / SimCLR | 92,41 / 90,92 / 83,77 % | EURWEB | Table II, §V-B |
| Macro F1 рівень 4: RoBERTa / ViT / SimCLR | 54,27 / 42,65 / 23,87 % | EURWEB | Table II |
| Крос-платформа (train Zalando → 39 платформ), hF1: ViT / CLIP Concat / CLIP MLP | 86,63 / 93,78 / 91,88 % | EURWEB | Table III, §V-D |
| Крос-платформа, Macro F1 рівень 4: ViT / CLIP Concat / CLIP MLP | 40,42 / 61,79 / 61,22 % | EURWEB | Table III |
| Рекатегоризація «Shoes»: нових підкатегорій / чистота L3 / L4 / повний набір | 7 / 89 % / 86,4 % / 85 % | Zalando shoes | §V-C |

## 6. Що бере огляд
- **§10 (мультимодальність), П4:** найближчий за постановкою до CPV аналог (товарна номенклатура, текст + зображення, багато джерел даних). Дві емпіричні тези: (1) CLIP-простір + пізнє злиття дає найвищий hF1 (98,59 %) при різноманітних даних; (2) при переносі на невидимі платформи просте раннє злиття стійкіше (93,78 vs 91,88 %, Table III) — «complex fusion methods excel with diverse training data, whereas simpler strategies generalize better to unseen platforms» (§VII). ВАЖЛИВО для П4: це перенос між ДЖЕРЕЛАМИ при спільній таксономії, а не між таксономіями; перенос структури між таксономіями (cross-domain) стаття не досліджує — гетерогенні власні таксономії платформ попередньо відображено в Google Product Taxonomy (§III, §VI).
- **§8.2 (HTC) / §8.1:** top-down порівнева класифікація з динамічним маскуванням як R=2; макро-F1 падає з рівнем (99,32 → 98,23 % у домені; 91,70 → 61,79 % крос-платформно) — глибина + дисбаланс.
- **§8.5 / §13:** рекатегоризація = навчена (кластерна) ДОБУДОВА заданої таксономії (learned над given) — приклад для відкритої проблеми «еволюція таксономії» (нові підкатегорії, чистота ≥ 85 %).
- **§11.2 / T10:** приватна колекція 271 700 × 40 платформ, глибина ≤ 5, L надруковано лише для рівнів 2–3.
- **§12 / T12:** hP/hR/hF (Kiritchenko-тип, множини предків, eq. 1–3, §IV-E) поруч із Macro/Weighted F1 — явне обґрунтування, чому плоскі метрики недостатні для ієрархії.
- **§7.8 / §14:** двоетапний вивід (дешева текстова модель → мультимодальна для низьковпевнених) як індустріальний компроміс вартість/точність (§VI).

## 7. Цитати ≤15 слів
- «Skewed product distributions hinder robust training for long-tail categories» (§I)
- «a binary mask zeros out non-child categories in the Softmax layer of the next level» (§IV-C)
- «simpler early-fusion methods generalize more effectively to unseen platforms» (Abstract)
- «Retailers varied substantially in their taxonomy depth and granularity» (§VI)
- «predicting “Shoes” instead of “Sneakers” should not be penalized as harshly as predicting “Handbags”» (§IV-E)

## 8. Розбіжності, застереження, зв'язки
- max_L індексу null → 56 (рівень 3, §III-A) як нижня межа; повне число листків/вузлів рівня 4 не надруковано — у T6/T10 позначати «≥ 56 (L3)».
- Підказка індексу M «cross-modal-in-domain (…cross-platform generalisation within e-commerce)» підтверджена; description_uk говорить про «перенос між джерелами даних» — коректно, це не cross-domain у сенсі рубрики.
- Анотація: «cluster purities above 86 %»; §V-C: рівень 4 — 86,4 %, на повному шумному наборі Zalando — 85 % → «above 86 %» справедливо лише для відфільтрованих даних.
- Table II не вказує, на якому наборі навчено (Zalando чи всі 40 платформ) — §IV-A каже, що фінальні експерименти виконано на обох; Table III явно — навчання лише на Zalando.
- Порівняння in-domain vs cross-platform (hF1 98,59 vs 91,88 % для CLIP MLP) змішує зміну train-set і зміну test-set; авторський висновок про «узагальнення» спирається на різницю між стратегіями злиття в Table III, а не на різницю Table II–III.
- Код/дані не оприлюднено (індустріальний партнер EURWEB) → code_available=false.
- Зв'язки: [13] — джерело динамічного маскування; Rakuten [24] як публічний бенчмарк товарної категоризації; LLM-підходи до таксономій [4, 5, 11] відкинуті через вартість/латентність (§II-A).
