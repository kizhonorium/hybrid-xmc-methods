# li2025hierarchyaware — Hierarchy-Aware Fine-Tuning of Vision-Language Models

**Бібл.:** Li J., Gangireddy R., Akcay S., Cheng W., Hu J. Hierarchy-Aware Fine-Tuning of Vision-Language Models. arXiv:2512.21529, грудень 2025 (препринт; конференційної версії не знайдено) · статус: verified (arXiv)
**Повний текст:** прочитано повністю (локальний pdftotext -layout, arXiv v1; вибірково: анотація, §2.3, §3.1–3.2, §4.1–4.6, Tables 1, 3, 4, 6, 7)

## 1. Проблема, яку розв'язує
Адаптація vision-language моделей (VLM, CLIP) до ієрархічної класифікації: стандартні підходи трактують мітки як плоскі категорії, потребують повного донавчання і дають неузгоджені передбачення між рівнями таксономії (Abstract, p. 1). Потрібен параметр-ефективний спосіб (LoRA), що водночас забезпечує вертикальну (шлях) і горизонтальну (сиблінги) узгодженість.

## 2. Метод (механізм)
CLIP + LoRA в обох вежах (§4.3, p. 5). Для кожного рівня l будуються текстові промпти класів; логіти рівня — косинусна подібність вбудовування зображення v і текстового вбудовування класу t_c^(l) (Eq. 4, p. 3). Повна втрата L = L_CE + λ1·L_TP-KL + λ2·L_HiSCE (p. 3):
1. **Hierarchy-Sibling Smoothed Cross-Entropy (HiSCE), §3.1, p. 3.** Порівнева матриця згладжування T^(l): істинному класу 1−ε_l, масу ε_l рівномірно розділено між сиблінгами S(i) (спільний батько), решті класів 0 (Eq. 1). Горизонтальна узгодженість усередині рівня.
2. **Tree-Path KL Divergence (TP-KL), §3.2, p. 3** (запозичено з [27], де запропоновано для CNN). Лог-softmax усіх рівнів конкатенуються в спільний «розподіл шляху»; KL до конкатенованого one-hot шляху істини Y = (1/L)[1_y(L); …; 1_y(1)] (Eq. 2–3). Вертикальна узгодженість «корінь → лист».
Ваги λ1, λ2 підбирає Optuna (100 спроб) за валідаційною точністю (§4.6, p. 7). TP-KL без CE «causes severe performance drops» (Table 7, p. 7), тож на практиці обидві втрати — доданки до CE.
Джерело штрафу: сиблінги (бінарно: сиблінг/не-сиблінг) і шлях; жодної градуйованої відстані в дереві (LCA/глибина), жодного частотного члена. Одна мітка на рівень. Розбиття простору міток немає — усі класи рівня порівнюються з зображенням у спільному просторі.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | cross-modal-in-domain | stated |
- **P=none:** на кожному рівні softmax по всіх класах рівня через image–text подібності (Eq. 4); індексу/кластерів немає.
- **G=given-taxonomy:** зовнішні таксономії — біологічні (order→family→species; для CUB рівні додано за [4]), виробник→сімейство→варіант, таксономія хвороб (Table 1, p. 5; §4.1, p. 4).
- **R=3:** обидва внески — доданки функції втрат (Eq. 1–3); стаття сама позиціонує підхід як loss-based hierarchy-aware learning (§2.3, p. 2).
- **W=none:** дисбаланс/хвіст не розглядаються; текстові назви класів слугують головою класифікатора, а не механізмом хвоста.
- **M=cross-modal-in-domain:** одна таксономія, вхід — зображення, мітки — текстові промпти, втрата обчислюється на image–text подібностях у спільному просторі вбудовувань.
Додатково: hybrid=false (двовежова VLM — один тип компонентів, без tree/ANN); uses_tree_distance=false; uses_given_taxonomy=true; multilabel=false; partition_pipeline=false.

## 4. Датасети й масштаб
| Колекція | L (листки) | Рівні (High→Low) | N | Джерело |
|---|---|---|---|---|
| CUB-200-2011 | 200 | order 13 / family 38 / species 200 (3) | 11 788 (5 994 train / 5 794 test) | Table 1, p. 5; §4.1, p. 4 |
| FGVC-Aircraft | 100 | manufacturer 30 / family 70 / variant 100 (3) | 10 000 | Table 1, p. 5; §4.1, p. 4 |
| ChestX-ray14 | 14 | supercategory 3 / subcategory 9 / disease 14 (3) | >112 000 | Table 1, p. 5; §4.1, p. 4 |
| Butterfly-200 | 200 | family 5 / subfamily 23 / genus 116 / species 200 (4) | ≈25 000 | Table 1, p. 5; §4.1, p. 4 |
**max_L:** 200 (Table 1, p. 5: CUB-200-2011 і Butterfly-200).

## 5. Метрики та ключові числа
Метрики (§4.2, pp. 4–5): Accuracy (макро по рівнях); wAP — зважена середня точність із більшою вагою тонких рівнів (Eq. 5); **Full-Path Accuracy (FPA)** = n_ac/N — частка зразків, правильних на всіх рівнях; **Tree-based Inconsistency Error (TICE)** = n_ic/N — частка неузгоджених шляхів.
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| FPA / TICE, CLIP-LoRA + CE (базова) | 50.2 / 21.9 | CUB-200-2011 | Table 3, p. 6 (= λ=0 у Table 4) |
| FPA / TICE, + TP-KL λ=2 | 72.0 / 7.5 | CUB-200-2011 | Table 4, p. 6 |
| FPA / TICE, + TP-KL λ=2 | 61.6 / 9.8 | FGVC-Aircraft | Table 4, p. 6 |
| FPA / TICE, + TP-KL λ=2 | 45.0 / 7.0 | ChestX-ray14 | Table 4, p. 6 |
| FPA / TICE, + TP-KL λ=2 | 77.1 / 4.7 | Butterfly-200 | Table 4, p. 6 |
| FPA / TICE, CE + HiSCE | 71.1 / 6.3 | CUB-200-2011 | Table 6, p. 7 |
| FPA / TICE, CE + HiSCE | 57.0 / 11.7 | FGVC-Aircraft | Table 6, p. 7 |
| Acc / FPA, Joint (TP-KL + HiSCE, Optuna) | 85.1 / 72.9 | CUB-200-2011 | Table 7, p. 7 |
| Acc / FPA, Joint | 69.4 / 61.5 | FGVC-Aircraft | Table 7, p. 7 |
| Acc / FPA, Joint | 87.1 / 77.5 | Butterfly-200 | Table 7, p. 7 |
| Acc / FPA, TP-KL only (без CE) | 32.1 / 4.6 | CUB-200-2011 | Table 7, p. 7 |
Текст: «+21.8 FPA and –14.4 TICE on CUB-200-2011» для λ=2 (§4.4, p. 5). Приріст міряли FPA↑ і TICE↓ (узгодженість шляху), а також accuracy/wAP.

## 6. Що бере огляд
- **§8.4 (T8):** дві форми R=3 — згладжування по сиблінгах і KL по шляху; стовпці T8: джерело штрафу — сиблінги + шлях; d_T — ні (бінарна сусідність, без градуйованої відстані); n_l — ні; single-label per level; max L = 200; partition — ні; модальність — cross-modal-in-domain (image + text-label); колекції — CUB-200-2011, FGVC-Aircraft, ChestX-ray14, Butterfly-200; метрика приросту — FPA, TICE.
- **§10:** приклад ієрархічної втрати, що живе у спільному image–text просторі VLM — міст між зображеннями і текстовими ознаками міток (label-features як класифікаторна голова).
- **§12 (T12):** FPA і TICE — метрики узгодженості шляху; бачать структуру (шлях), не бачать рідкісності; TICE не є метрикою відстані.
- **§6 (T6):** ⟨none, given-taxonomy, 3, none, cross-modal-in-domain⟩.
- **§13:** L≤200, один шлях, без розбиття.

## 7. Цитати ≤15 слів
- "Standard approaches treat labels as flat categories and require full fine-tuning" — Abstract, p. 1.
- "Both losses work in the VLM's shared embedding space" — Abstract, p. 1.
- "TP-KL alone causes severe performance drops across datasets" — §4.6, p. 7.

## 8. Розбіжності, застереження, зв'язки
- Конфлікт підказок індексу за M: hier-losses → cross-modal-in-domain; multimodal → «image (VLM shared embedding; textual class prompts)». Розв'язано на користь cross-modal-in-domain: вхід — зображення, але й класифікатор, і втрата працюють на image–text подібностях однієї таксономії; для стовпця «модальність» у T8 зазначаємо «image + text labels».
- TP-KL не є внеском цієї статті (запозичено з [27]); новизна — HiSCE та перенесення обох втрат у простір VLM з LoRA.
- ChestX-ray14 у своїй природі мультиміткова, але тут використана як single-path (FPA/TICE визначені для одного шляху); TICE для деяких конфігурацій у Table 3 не надруковано («–»).
- Код: явного репозиторію в тексті немає; є посилання на архів GSoC 2025 (p. 2) → code_available=null.
- Зв'язки: bertinetto2020making (soft labels за LCA — градуйована версія HiSCE), jiang2025hcal (HVR як споріднена метрика узгодженості), koloski2026maple (текстові описи вузлів у VLM-подібній схемі).

---
## Сайдкар: `lit/cards/li2025hierarchyaware.json`
