# zhang2023longtailed — DEPL: щільний пошук за згенерованими псевдоописами міток для хвоста XMTC (BoW-SVM → ключові слова → BERT dual-encoder)

**Бібл.:** Zhang R., Wang Y.-S., Yang Y., Yu D., Vu T., Lei L. Long-tailed Extreme Multi-label Text Classification by the Retrieval of Generated Pseudo Label Descriptions. Findings of EACL 2023, pp. 1092–1106. DOI: 10.18653/v1/2023.findings-eacl.81 · arXiv: 2204.00958 · статус: verified (Crossref)
**Повний текст:** прочитано повністю — але це arXiv v1 (2 Apr 2022, заголовок «…with Generated Pseudo Label Descriptions»); нумерація сторінок нижче — за v1 (pdftotext), не за EACL-версією (1092–1106). Змістовних розбіжностей між версіями перевірити немає змоги.

## 1. Проблема, яку розв'язує
Хвіст XMTC: на Wiki10-31K X-Transformer має macro-F1@19 «close to 0 … for nearly half of the total labels» (Figure 1, p. 1); стандартна micro-P@k «dominated by the system's performance on common labels» (§1, p. 1–2). Автори явно кажуть, що слабкість SOTA на хвості «has been largely overlooked in the recent literature» (§1, p. 1). Причина за їхнім аналізом (§4.1, p. 5): при BCE градієнт по ознаках документа відштовхує φ(x) від негативних міток; хвостова мітка «appears more often as negative», тому спільний екстрактор ознак «is unlikely to encode tail label information», а вільно навчуване вбудовування мітки w_l «inundated with» негативними оновленнями (§4.1, p. 5–6). Ієрархічні методи (Gopal & Yang 2013; Gopal et al. 2012) і «clustering-based divide-and-conquer» (Parabel, Bonsai, X-Transformer) згадані лише як попередня робота (§1, p. 1) — структура міток у DEPL не використовується.

## 2. Метод
DEPL — «a neural retrieval framework with generated pseudo label descriptions» (§3.1, p. 3). (1) Лінійний SVM на tf-idf (hinge-втрата, §3.2, p. 3) навчається як звичайний OvA-класифікатор; для кожної мітки беруться top-k токенів за вагою w_l^svm (top-20, обрізка до 16 після BERT-токенізації як дефолт, §5.4, p. 7) і дописуються до назви мітки: pseudo_label(l) = label_name(l) ⊕ keywords(l) (§3.2, p. 4). (2) Двоенкодер на спільному BERT-base: f_dual(x,l) = ⟨φ_doc(x), φ_label(text(l))⟩, де φ_doc — CLS+лінійний пулер, φ_label — середнє останнього шару по токенах опису (eq. 1–2, §3.3, p. 4); модель без псевдоописів (лише назва) — DE-ret, з ними — DEPL. (3) Навчання з in-batch негативами: для батчу вибірка міток = усі позитивні + top-негативи SVM як «hard negatives» (10 на приклад) + випадкові (§3.3 «Learning with Negative Sampling», p. 4–5; §5.4, p. 7); втрата L_dual — бінарна логістична по вибраній підмножині S_b. (4) DEPL+c: класифікатор f_dense(x,l)=⟨φ_doc(x), w_l^neural⟩ і ретривер усереднюються f_cls-dual = (σ(f_dual)+σ(f_dense))/2 при спільному BERT-енкодері (eq. 4, §3.4, p. 5); ретривер ініціалізується попередньо навченим BERT-класифікатором (§5.4, p. 7). (5) §4 (p. 5–6): визначення δ-обмеженого «sparse keyword embedding», Theorem 3 — верхня межа ймовірності, що нейронна модель помиляється там, де sparse-модель права, тобто «lower bound performance of DEPL over the sparse classifier». Гібридизація: sparse BoW (генерує описи + hard negatives) + щільний dual-encoder-пошук + щільний OvA-класифікатор; жодного дерева/індексу/кластерів.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | label-features | text | stated (W, M) / inferred (P, G, R) |
- **P=none** — простір міток не розбивається: dual-encoder скорить усі мітки (негативи вибираються SVM'ом і випадково в межах батчу, §3.3, p. 4–5), ANN-індекс не згадується.
- **G=none** — жодної таксономії чи навченої ієрархії; мітки — категорії Amazon, теги Wikipedia, дескриптори EUR-Lex (§3.2, p. 3; Table 1, p. 7).
- **R=0** — структура міток ніде в навчанні не фігурує; hard negatives беруться з рангу sparse-класифікатора, не з дерева.
- **W=label-features** — механізм хвоста — збагачення подання мітки текстом (назва ⊕ згенеровані ключові слова) та заміна вільного w_l на φ_label(text(l)), що дає «strong inductive bias on tail label prediction» (§3.1, p. 3); це найближча категорія; вторинно — augmentation (генерація тексту міток). Перезважування/propensity у навчанні немає — PSP лише як метрика (§5.2, p. 7).
- **M=text** — три текстові колекції (Table 1, p. 7).

## 4. Датасети й масштаб
| Колекція | L | N train / test | L̄_d | \|L_tail\| (1–9 прикл.) | Джерело |
|---|---|---|---|---|---|
| EURLex-4K | 3 956 | 15 539 / 3 809 | 5.30 | 2 413 (63.48 %) | Table 1, p. 7; §5.1, p. 7 |
| Wiki10-31K | 30 938 | 14 146 / 6 616 | 18.64 | 26 545 (88.65 %) | Table 1, p. 7; §5.1, p. 7 |
| AmazonCat-13K | 13 330 | 1 186 239 / 306 782 | 5.04 | 3 936 (29.53 %) | Table 1, p. 7; §5.1, p. 7 |
**max_L:** 30 938 (Wiki10-31K, Table 1, p. 7; L_unit: плоскі мітки/листки). Визначення хвоста: «1 ∼ 9 positive training instances» (Table 1 caption, p. 7) — для T10 частка міток <5 прикладів не подана, лише <10.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| PSP@1 / @3 / @5, DEPL (AttentionXML: 44.20 / 50.85 / 53.87) | 45.60 / 52.28 / 53.52 | EURLex-4K | Table 3, p. 8 |
| PSP@1 / @3 / @5, DEPL+c | 44.60 / 52.74 / 54.64 | EURLex-4K | Table 3, p. 8 |
| PSP@1 / @3 / @5, DEPL (AttentionXML: 14.49 / 15.65 / 16.54; X-Transformer: 13.52 / 14.62 / 15.63) | 16.30 / 16.26 / 16.27 | Wiki10-31K | Table 3, p. 8 |
| PSP@1 / @3 / @5, DEPL+c | 14.90 / 15.53 / 16.20 | Wiki10-31K | Table 3, p. 8 |
| PSP@1 / @3 / @5, DEPL (AttentionXML: 53.94 / 68.48 / 76.43) | 55.94 / 70.01 / 76.87 | AmazonCat-13K | Table 3, p. 8 |
| PSP@1 / @3 / @5, SVM (tf-idf, власна реалізація) | 39.18 / 48.31 / 53.37; 11.84 / 14.00 / 15.81; 51.83 / 65.41 / 72.82 | EURLex / Wiki10 / AmazonCat | Table 3, p. 8 |
| P@1 / @3 / @5, DEPL+c | 86.43 / 73.77 / 62.19 | EURLex-4K | Table 4, p. 9 |
| P@1 / @3 / @5, DEPL+c (XLNet-APLC: 88.99 / 78.79 / 69.79) | 87.32 / 77.05 / 67.39 | Wiki10-31K | Table 4, p. 9 |
| P@1 / @3 / @5, DEPL (чистий ретривер) | 84.54 / 73.44 / 64.75 | Wiki10-31K | Table 4, p. 9 |
| P@1 / @3 / @5, DEPL+c (X-Transformer: 95.75 / 82.46 / 67.22) | 96.16 / 82.23 / 67.65 | AmazonCat-13K | Table 4, p. 9 |
| Macro-F1@k на хвості (k=5; k=19 для Wiki10) | DEPL найкращий на всіх трьох; SVM ≥ усіх Transformer-класифікаторів | усі три | Figure 3, p. 8; §6.1, p. 8 |
| Абляція DE-ret (лише назва мітки) vs DEPL: ΔP@5 / ΔPSP@1 | −10.74 / −5.43 | Wiki10-31K | Table 6, p. 10 |
| Абляція w/o pre-train: ΔP@1 / ΔPSP@1 | −6.81 / −6.87 | EURLex-4K | Table 6, p. 10 |
| Абляція w/o hard negative: ΔP@3 | −5.54 | Wiki10-31K | Table 6, p. 10 |
| Гіперпараметри: батч 500 (Wiki10) / 300; 10 hard negatives; довжина псевдоопису 16 | — | — | §5.4, p. 7 |

## 6. Що бере огляд
- §9 (хвіст): один із найчистіших доказів тези «long-tail-література лікує хвіст через подання/частоту, а не структурну відстань»: механізм — текстове подання міток + пошук; жодного d_T, ієрархії чи кластерів. Показує компроміс голова/хвіст: на Wiki10-31K DEPL найкращий за PSP і macro-F1, але гірший за P@k (§6.2, p. 9) — аргумент для §12 про розбіжність метрик. Ключове спостереження: tf-idf-SVM б'є усі Transformer-класифікатори на хвості за macro-F1 (§6.1, p. 8).
- §7.5 (ознаки міток) / §7.6 (двоенкодери): W=label-features зі ЗГЕНЕРОВАНИМ (а не заданим) текстом міток — відмінність від SiameseXML/DECAF, що припускають наявність якісних описів (§2, p. 3); hard negatives від sparse-моделі замість ANN-негативів.
- §7.1 / T6: ⟨none, none, 0, label-features, text⟩; hybrid=true (sparse BoW + dense retrieval + dense classifier, спільний енкодер); partition_pipeline=false; max L = 30 938.
- §11 / T10: три колекції з часткою міток із 1–9 прикладами (63.48 % / 88.65 % / 29.53 %, §5.1, p. 7).
- §12 / T12: P@k, PSP@k і macro-F1@k із явною аргументацією, чому PSP «is a micro-averaged metric … still affected by the high frequency labels» (§6.1, p. 8); T13: у Table 3 заголовок каже «P@k», колонки — PSP@k (див. §8).

## 7. Цитати ≤15 слів
- «poor performance of XMTC classifiers on tail labels has been largely overlooked» (§1, p. 1)
- «a neural retrieval framework with generated pseudo label descriptions» (§3.1, p. 3)
- «providing a strong inductive bias on tail label prediction» (§3.1, p. 3)
- «the feature extractor is unlikely to encode tail label information» (§4.1, p. 5)
- «SVM model can outperform all the pre-trained Transformer-based models on the tail label prediction» (§6.1, p. 8)
- «we uncover a trade-off between the head label and tail label prediction» (§6.2, p. 9)

## 8. Розбіжності, застереження, зв'язки
- taxonomy_conflict в індексі — лише формулювання W («label-features (generated pseudo descriptions) + dense retrieval» vs «label-features»); обидві підказки збігаються з текстом → W=label-features, конфлікту по суті немає.
- Прочитано arXiv v1 (2022) із назвою «…with Generated Pseudo Label Descriptions»; цитується EACL 2023 Findings (назва «…by the Retrieval of…»). Індекс каже, що розміри бенчмарків не подано в анотації — у тексті вони є (Table 1, p. 7); max_L=30 938 (індекс: null).
- Table 3: підпис «results … in P@k on the labels with 1 ∼ 9 positive training instances», але стовпці — PSP@1/3/5, а текст (§6.1) називає її PSP-таблицею → для T13 брати як PSP@k; чи обчислено PSP на всьому тестовому наборі чи лише на хвостових мітках — з тексту не однозначно.
- Значення macro-F1 у Figure 3 (p. 8) витягнуті з рисунка й непридатні для точного цитування — беру лише якісний висновок.
- Код: у v1 посилання на власний репозиторій відсутнє (згадано лише APLC-XLNet github для даних, §5.1) → code_available=false (не заявлено).
- Складність не подана формально; практичний прийом — in-batch вибірка міток, бо «calculating all the label embeddings for each batch is … prohibitive» (§3.3, p. 4).
- Зв'язки: другий автор (Y.-S. Wang) — перший автор RAEXMC; hard negatives від sparse-моделі — дешева альтернатива ANN-негативам Slice/NGAME; протилежність RAG-labels у franca2025xcoretriev (там опис генерує LLM, тут — SVM-ваги).
