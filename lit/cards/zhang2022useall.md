# zhang2022useall — HiMulCon / HiConE / HiMulConE: ієрархічне мультирівневе контрастивне навчання з порівневим штрафом і обмеженням монотонності (зображення)

**Бібл.:** Zhang S., Xu R., Xiong C., Ramaiah C. Use All The Labels: A Hierarchical Multi-Label Contrastive Learning Framework. CVPR 2022. DOI: 10.1109/CVPR52688.2022.01616 · arXiv: 2204.13207 · статус: verified (arXiv API + Crossref)
**Повний текст:** прочитано повністю (arXiv-версія; сторінки за розміткою pdftotext, 1–8 + додаток).

## 1. Проблема, яку розв'язує
Контрастивні фреймворки (SimCLR, SupCon) «focus on leveraging a single supervisory signal» (Abstract), тому не використовують решту рівнів ієрархічної мультимітки (категорія → продукт → варіація у DeepFashion; рід → вид у iNaturalist) і погано узагальнюються на невидимі класи та суміжні задачі (пошук, кластеризація). Мета — вивчити ЄДИНЕ вкладення, що зберігає відношення між класами на всіх рівнях («preserve the hierarchical relationship between classes», Abstract).

## 2. Метод
Двофазна схема SupCon-типу: енкодер + проєкційна голова навчаються з усіма рівнями міток, потім заморожуються, а лінійний класифікатор тренується окремо (§3.1, p. 3). Пари-позитиви на рівні l — зображення, чий найнижчий спільний предок (LCA) лежить на рівні l (§3.1, p. 3). **HiMulCon** (eq. 4, p. 4): сума по рівнях l∈L контрастивних втрат SupCon-виду, кожна помножена на λₗ = F(l) — «a fixed penalty for each level in the hierarchy», F евристична і «scales with l» (p. 4): пари з високих рівнів (ближчі у дереві) штрафуються сильніше, отже стягуються ближче; пари з нижчим LCA автоматично стають «hard negatives». **HiConE** (eq. 6, p. 4): обмеження, що втрата пари з рівня l−1 ніколи не менша за максимальну втрату пар рівня l, обчислюється послідовно від L до 0 — контрастивний аналог ієрархічного обмеження «клас ⇒ предки» (Wehrmann 2018, Giunchiglia 2020). **HiMulConE** (eq. 7, p. 4) = λₗ-штраф + обмеження. Додатково — ієрархічне батч-семплювання, щоб кожен батч містив пари на всіх рівнях (§3.5, p. 4). При одному рівні HiMulCon зводиться до SupCon (p. 4). Гібридизації в сенсі рубрики немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | image | stated (G, M, R) / inferred (P, W) |
- **P=none** — контрастивне навчання вкладення + плоский класифікатор; простір міток не розбивається.
- **G=given-taxonomy** — рівні міток задані датасетами: WordNet-ієрархія ImageNet (з бібліотеки Robustness), 3 рівні DeepFashion, рід/вид iNaturalist, категорія/CAD-ID ModelNet40 (§4.1, p. 5).
- **R=3** — явні структурно-зважені доданки: порівневий множник λₗ=F(l) (eq. 4) та обмеження монотонності втрат по рівнях (eq. 6); факторизації/декодування по дереву немає, вивід — плоский класифікатор над замороженим вкладенням.
- **W=none** — жодного механізму частоти/хвоста; ієрархічне батч-семплювання (§3.5) балансує РІВНІ, а не рідкісні класи.
- **M=image** — ImageNet, DeepFashion In-Shop, iNaturalist, ModelNet40 (Table 1, p. 5).

## 4. Датасети й масштаб
| Колекція | L (класів) | Рівнів | N | Джерело |
|---|---|---|---|---|
| ImageNet | не надруковано (WordNet-ієрархія) | багато (WordNet) | не надруковано | §4.1, p. 5 |
| DeepFashion In-Shop | не надруковано | 3 (category / product ID / variation) | не надруковано | §1, §4.1, p. 5 |
| iNaturalist | не надруковано | 2 (genus / species) | не надруковано | §4.1, p. 5 |
| ModelNet40 | 40 (22 seen / 18 unseen) | 2 (category / CAD ID) | 3 183 CAD-моделей | §4.1, p. 5; Appendix A |
**max_L:** null — для ImageNet/iNaturalist число класів у тексті не надруковано; єдине надруковане — 40 (ModelNet40).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Top-1 acc, HiMulConE (SupCon / CE / Guided) | 79.14 (78.70 / 77.60 / 76.60) | ImageNet | Table 1, p. 5 |
| Top-1 acc, HiMulConE (SupCon) | 73.21 (72.82) | DeepFashion | Table 1, p. 5 |
| Top-1 acc, HiMulConE (SupCon) | 59.40 (57.28) | iNaturalist | Table 1, p. 5 |
| Top-1 acc, HiMulConE (SupCon / Guided) | 88.46 (81.60 / 83.49) | ModelNet40 | Table 1, p. 5 |
| Top-1 seen / unseen, HiMulConE (SupCon 81.46 / 73.93) | 80.52 / 75.29 | DeepFashion | Table 2, p. 6 |
| Top-1 seen / unseen, HiMulConE (SupCon 88.33 / 79.28) | 89.45 / 85.37 | ModelNet40 | Table 2, p. 6 |
| Retrieval MAP, HiMulConE (SupCon) | 35.6 (31.5) / 66.9 (61.5) / 26.0 (21.6) | DeepFashion / iNaturalist / ModelNet40 | Table 4, p. 6 |
| NMI category / product, HiMulConE (SupCon 0.57 / 0.68) | 0.59 / 0.81 | DeepFashion | Table 3, p. 6 |
Приріст найбільший на «unseen»-розбиттях і в пошуку (+4–5 MAP), тобто в задачах, чутливих до структури вкладення, а не в класифікації (+0.4–2 п. top-1, крім ModelNet40).

## 6. Що бере огляд
- §8.4 / T8: форма втрати — **контрастивна** (SupCon-узагальнення); джерело штрафу — **РІВЕНЬ найнижчого спільного предка** пари (λₗ=F(l)) + порівневе обмеження монотонності (HiConE); d_T у втраті — строго ні (штраф індексується номером рівня, не парною відстанню; для рівневих міток фіксованої глибини це монотонна функція LCA-глибини, тобто грубий проксі d_T — примітка в T8); nₗ — ні; multi-label у сенсі «кілька рівнів на об'єкт» (single-path); max L — не надруковано; partition — ні; модальність — зображення (+CAD); метрики приросту — top-1, MAP, NMI.
- §7.6: втрата на просторі вкладень, безпосередньо переносна на двоенкодерні XMC-конвеєри (ієрархічні позитиви замість плоских); аргумент, що ієрархія дає «hard negative mining» задарма (p. 4).
- §10 (мультимодальність): єдина «image»-робота пакета; автори у висновках згадують перенесення на «modalities and multi-modal settings» (p. 7).
- §12: оцінювання на seen/unseen та через retrieval/NMI — приклад метрик, чутливих до структури вкладення, відсутніх у XMC-практиці.

## 7. Цитати ≤15 слів
- «jointly apply a hierarchical penalty to the contrastive loss, and enforce the hierarchy constraint» (Abstract, p. 1)
- «a fixed penalty for each level in the hierarchy» (§3.2, p. 4)
- «The supervised contrastive loss is therefore a special case of the HiMulCon» (§3.2, p. 4)
- «A limitation of our approach is the requirement of hierarchical labels» (§5, p. 7)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy, 3, none, image⟩ — підтверджена.
- **uses_tree_distance:** індекс — «no tree-distance metric»; підтверджую false у строгому сенсі, але фіксую, що λₗ прив'язана до рівня LCA — це найпростіша форма «структурного» множника; F(l) евристична, вибір F — лише в додатку.
- Ієрархії тут неглибокі (2–3 рівні) й single-path (одна мітка на рівень); «multi-label» у назві означає «мультирівневі мітки», а не XMC-мультиміткову постановку — для T8 позначити «single-path multi-level».
- max_L: у тексті надруковано лише 40 класів ModelNet40; L для ImageNet (1 000 у стандартній конфігурації) і iNaturalist у файлі відсутні → null.
- Усі бейзлайни відтворені авторами (підпис Table 1) — числа не з оригінальних робіт.
- Код: https://github.com/salesforce/hierarchicalContrastiveLearning (Abstract) → code_available=true.
- Зв'язок із HTC-текстовими контрастивними втратами (wang2022incorporating, ji2023hierverb): там позитиви будуються з тексту/вербалізаторів, тут — із рівнів міток; спільний знаменник — R=3 без d_T.
