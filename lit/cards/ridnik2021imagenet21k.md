# ridnik2021imagenet21k — ImageNet-21K Pretraining for the Masses (ImageNet-21K-P + semantic softmax над ієрархією WordNet)

**Бібл.:** Ridnik T., Ben-Baruch E., Noy A., Zelnik-Manor L. ImageNet-21K Pretraining for the Masses. NeurIPS 2021 Datasets and Benchmarks Track; arXiv:2104.10972v4 [cs.CV], 5 Aug 2021 · статус: verified (DBLP; arXiv match 1.0).
**Повний текст:** прочитано повністю (анотація, §1–3, Табл. 1–2, Додатки A, C.1–C.3, I, J.1; Fig. 4 — лише графік без надрукованих чисел).

## 1. Проблема, яку розв'язує
ImageNet-21K (14 197 122 зображень, 21 841 клас, §1, p. 1) майже не використовували для донавчання через: (а) мітки з WordNet не взаємовиключні — зображення позначене одним синсетом, «not necessarily at the highest possible hierarchy» (корова може бути «animal» або «cow», §1, p. 1; Fig. 2, p. 4); (б) немає офіційного train/val-розбиття; (в) сильний дисбаланс — «some classes contain only 1-10 samples, while others contain thousands of samples» (§2.1, p. 3); (г) 1,3 ТБ сирих даних. Мета — зробити ефективне донавчання на ImageNet-21K доступним і показати виграш для багатьох архітектур (Abstract).

## 2. Метод
**Дані (ImageNet-21K-P):** (1) вилучено класи з <500 зображень → 12 358 688 зображень, **11 221 клас** («reduced the number of total classes by half, but removed only 13% of the original pictures», §2.1, p. 3); (2) валідація — 50 зображень на клас; (3) ресайз до 224 (1,3 ТБ → 250 ГБ) (§2.1, p. 3). **Семантична структура:** за гіпонім/гіперонім-зв'язками WordNet побудовано семантичне дерево; кожна одиночна мітка розгортається у ланцюжок предків («animal, vertebrate, bird, aquatic bird, swan»); рівень (hierarchy) k = кількість предків; усього **11 рівнів** (0–10), більшість класів — на нижніх рівнях (§2.2, pp. 3–4; Fig. 4, Appendix A, p. 13). **Semantic softmax (§3.3, pp. 5–6):** замість одного softmax над 11 221 класом — 11 softmax-шарів, по одному на рівень ієрархії (на кожному рівні у зображення рівно одна істинна мітка); активуються лише рівні 0…k, де k — рівень оригінальної мітки (часткова розмітка не штрафується); втрати рівнів агрегуються з **вагами Wₖ = 1/Oₖ, Oₖ = Σ_{j<k} Nⱼ** (Nⱼ — кількість класів рівня j; eq. 2–3, p. 6), щоб нижні рівні, які активуються частіше, не домінували. Порівнюється з single-label (один softmax, CE) та multi-label (11 221 незалежних сигмоїд; ASL) — останнє названо «extreme multi-tasking» і «extreme imbalancing» (§3.2, pp. 5). Semantic KD (§3.4, p. 6) добудовує відсутні мітки предків учителем. Не гібрид у сенсі рубрики (один енкодер + структурована втрата).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | image | inferred |
- **P=none** — простір міток не розбивається на кластери для звуження кандидатів; порівневе групування у 11 softmax-шарів — це факторизація втрати за рівнями заданої таксономії, а не індекс (усі 11 221 логітів обчислюються для кожного зображення, §3.3, p. 6).
- **G=given-taxonomy** — WordNet-синсети та їх гіпонім/гіперонім-зв'язки задають дерево (§2.2, p. 3); нічого не навчається.
- **R=3** (головна) — явні порівневі доданки втрат Lₖ, зважені структурно виведеними коефіцієнтами Wₖ = 1/Σ_{j<k}Nⱼ (eq. 2–3, p. 6) — аналог порівневих доданків HMCN у рубриці. Вторинно **R=2**: сама факторизація на 11 взаємовиключних softmax-рівнів і активація лише рівнів 0…k — жорстке структурне обмеження; **R=0** для single-label/multi-label базлайнів («the hierarchical structure there is implicit», §3.3, p. 5).
- **W=none** — механізму для рідкісних міток немає: класи з <500 зображень **вилучено** (§2.1, p. 3); переважування Wₖ — за рівнем ієрархії, а не за частотою мітки; ASL для multi-label базлайну (Table 6, p. 14) стосується дисбалансу позитив/негатив. Найближча альтернатива — «reweighting» (лише порівневе).
- **M=image** — ImageNet-21K, downstream CV-колекції (Table 2, p. 7).

## 4. Датасети й масштаб
| Колекція | L | N | Глибина | Хвіст | Джерело |
|---|---|---|---|---|---|
| ImageNet-21K (сирий, Fall11) | 21 841 клас | 14 197 122 зобр. | — | «some classes contain only 1-10 samples» | §1, p. 1; §2.1, p. 3 |
| ImageNet-21K-P (Fall11, оброблений) | 11 221 клас | 12 358 688 зобр. (val 50/клас) | 11 рівнів (0–10) | класи <500 зобр. вилучено: (21 841−11 221)/21 841 = 48,6 % класів (обчислено з §2.1), −13 % зображень | §2.1, p. 3; §2.2, p. 4; Fig. 4, p. 13 |
| ImageNet-21K-P Winter21 | «10% fewer classes» (не надрук.; 522 500/50 = 10 450 — обчислено) | train 11 060 223; test 522 500 | — | — | Appendix I, p. 17 |
| Open Images v6 (порівняння) | 9 600 міток | 9 млн зобр. | — | — | Appendix J.1, p. 18 |
| Downstream: ImageNet-1K, iNaturalist 2019, CIFAR-100, Food 251, MS-COCO, Pascal-VOC, Kinetics 200 | — | — | — | — | §4, p. 7 |
**max_L:** 11 221 (§2.1, p. 3 — простір класів усіх експериментів, ImageNet-21K-P Fall11); сирий ImageNet-21K — 21 841 (§1, p. 1). **L_unit: all-nodes** — мітки ImageNet-21K охоплюють і внутрішні синсети («chair» і «furniture», §1, p. 1); частка листків не надрукована.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Downstream top-1, single / multi / semantic softmax / +KD (TResNet-M) | 81,1 / 81,0 / 81,4 / 82,2 | ImageNet-1K | Table 2, p. 7 |
| Downstream mAP | 80,8 / 80,6 / 81,3 / 82,2 | MS-COCO | Table 2, p. 7 |
| Downstream mAP | 88,1 / 87,9 / 89,7 / 89,8 | Pascal-VOC | Table 2, p. 7 |
| Downstream top-1 | 81,9 / 81,9 / 83,0 / 84,4 | Kinetics 200 | Table 2, p. 7 |
| Semantic softmax кращий за обидва базлайни | 6 із 7 колекцій | downstream | §4, p. 7 |
| Upstream single-label top-1 / top-5 (TResNet-M) | 45,3 / 75,2 (37–46 % проти 75–85 % на ImageNet-1K) | ImageNet-21K-P | Table 5, p. 14; C.1 |
| Upstream multi-label micro-mAP / macro-mAP: CE / focal / ASL | 47,3/73,9 · 47,4/74,1 · 48,5/74,7 | ImageNet-21K-P | Table 6, p. 14 |
| Upstream semantic-softmax accuracy (порівнева top-1, зважена кількістю класів рівня) Fall11 / Winter21 | 75,6 / 77,7 | ImageNet-21K-P | Table 11, p. 17; C.3, p. 14 |
| ImageNet-21K vs Open Images pretrain, top-1 | 81,4 vs 81,0 (ImageNet-1K); 72,0 vs 70,7 (iNaturalist) | downstream | Table 13, p. 18 |

## 6. Що бере огляд
- §11.2 / **T10**: найбільший загальнодоступний образний бенчмарк із заданою таксономією: L=21 841 (сирий) / 11 221 (експерименти), 11 рівнів WordNet, ~48,6 % класів із <500 зображень (обчислено з §2.1) — образна пара до текстових ієрархічних колекцій; стовпці depth=11 рівнів, tail_share=48,6 % (<500).
- §8.4 / **T8**: semantic softmax — ієрархічно-обізнана втрата: джерело штрафу — порівневі softmax + структурні ваги Wₖ; d_T не використовується; n_l не враховується (ваги за кількістю класів рівня, не за частотою мітки); single-label на рівні; max L=11 221; не в partition-конвеєрі; модальність image; приріст — Table 2 (+0,3…+1,6 п.п. над single-label).
- §7.4 / **T6**: ⟨none, given-taxonomy, 3, none, image⟩, hybrid=false, uses_given_taxonomy=true.
- §9 (хвіст): показовий контрприклад — хвіст не моделюється, а відсікається (<500), при цьому втрачається половина класів; §3.2 — «extreme imbalancing» як аргумент проти незалежних сигмоїд при великому L.
- §10 (мультимодальність): уні-модальний образний R=3-екземпляр; пряма аналогія «one softmax per level» до level-wise HTC у тексті.

## 7. Цитати ≤15 слів
- «make high-quality efficient pretraining on ImageNet-21K available for everyone» (Abstract, p. 1)
- «some classes contain only 1-10 samples, while others contain thousands of samples» (§2.1, p. 3)
- «reduced the number of total classes by half, but removed only 13%» (§2.1, p. 3)
- «the hierarchical structure there is implicit» (про multi-label training; §3.3, p. 5)
- «We avoid extreme multi-tasking (11, 221 uncoupled losses in multi-label training)» (§3.3, p. 6)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy (WordNet), 3, none, image⟩ — прийнята; R=2 (порівнева факторизація) зазначено як вторинне прочитання.
- max_L: індекс null («~21K implied») → текст: 21 841 (сирий) / 11 221 (експерименти); беру 11 221 як L експериментів, 21 841 — у datasets.
- Одиниця L — усі вузли (внутрішні синсети є мітками); частка листків і розподіл класів за рівнями надруковані лише графіком (Fig. 4, p. 13) — чисел не цитую.
- Winter21: «10% fewer classes and 6% fewer images» (p. 17) — точна кількість класів не надрукована; 10 450 = 522 500 / 50 — моє обчислення з правила «50 images per class» (§2.1), позначено як derived.
- Стаття — з треку Datasets & Benchmarks, але пропонує метод (semantic softmax) → is_method=true; для T10 беру лише дані.
- Пов'язано: bertinetto2020making (ієрархічні втрати на ImageNet/WordNet, d_T), rank/HXE-родина (§8.4); Open Images (9 600 міток) як мультиміткова образна альтернатива без заданої таксономії у порівнянні (Table 13).
- Код і ваги: github.com/Alibaba-MIIL/ImageNet21K (Abstract) → code_available=true.
