# he2026tara — TARA: вирівнювання представлень LMM з біологічними фундаментальними моделями для ієрархічного розпізнавання шляху міток

**Бібл.:** He H., Tan Z., Peng Y. Taxonomy-Aware Representation Alignment for Hierarchical Visual Recognition with Large Multimodal Models. CVPR 2026 (CVF Open Access, pp. 31124–31134); arXiv:2603.00431v2 (21 Mar 2026). DOI: — (IEEE DOI ще не зареєстровано, за індексом) · статус: verified (arxiv-api + CVF page, за індексом)
**Повний текст:** прочитано повністю (анотація, §1–5, Табл. 1–5, Alg. 1; текст arXiv v2, 12 с.)

## 1. Проблема, яку розв'язує
Ієрархічне візуальне розпізнавання (HVR): для зображення треба відновити повний шлях предків (y₀, …, y_L) у таксономічному дереві T = (Y, E), а не лише листок (§3.1, p. 3). LMM сильні у fine-grained-розпізнаванні відомих класів, але «often fail to maintain hierarchical consistency» — порушують шлях Animalia → Chordata → Aves → … → Dacnis cayana (§1, p. 1–2, Fig. 1), особливо для нових категорій, для яких мало або немає зображень (Abstract, p. 1).

## 2. Метод
LMM (Qwen2.5-VL-3B, Qwen3-VL-2B; §5.1, p. 5) навчається No-Thinking RFT (лише accuracy-reward, без reasoning-трейсу; §3.2, p. 3) почергово з двома втратами вирівнювання (Alg. 1, p. 5): (1) **L_V** — косинусне вирівнювання проміжних візуальних ознак LMM на шарі ℓ (через MLP-проєктор P_V) з ознаками візуального енкодера біологічної фундаментальної моделі (BFM: BioCLIP/BioCLIP2/BioCAP), навченої ієрархічним контрастним навчанням; «gradients do not flow into y_img» (eq. 1, §4.1, p. 4); (2) **L_C** — вирівнювання ембеддингу **першого токена відповіді** на шарі m з BFM-текстовим ембеддингом істинної мітки на запитаному рівні гранулярності (eq. 2, §4.2, p. 4); L_alignment = (L_V + L_C)/2 (eq. 3). Найкращі шари: L_V @ 14, L_C @ 28 із 28 (Table 3, p. 6). Задача сформульована як **4-варіантний VQA на кожен рівень таксономії** («what is its taxonomic classification at the <hierarchy> level? A… B… C… D…»), дистрактори — top-3 найсхожіші хибні мітки того самого рівня за SigLIP-косинусом між зображенням і назвами (§3.1, p. 3); шлях збирається з порівневих відповідей. Гібридизація в сенсі рубрики: LLM + нейронний енкодер-учитель (BFM) + embedding-based відбір дистракторів (SigLIP), але без явно побудованого індексу/дерева над мітками.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 4 | transfer | cross-modal-in-domain | inferred |
- **P=none** — простір міток не розбивається; кандидати на рівень — 4 варіанти (закритий VQA), обрані SigLIP-схожістю (§3.1, p. 3) — це звуження кандидатів embedding-ом, а не розбиття міток.
- **G=given-taxonomy** — біологічна таксономія iNat21 (шість рівнів, §5.1, p. 5); T = (Y, E) задано, не навчається (§3.1, p. 3).
- **R=4** — за Кодексом 2026-09-07 (TARA названо явно): цільова сутність виводу — шлях (y₀,…,y_L), головна метрика HCA = точний збіг усього шляху (eq. 4, p. 6). **Перевірка механізму:** на виводі модель відповідає окремо на кожному рівні; узгодженість НЕ примушується декодуванням; таксономія входить у навчання (а) через BFM-учителя, простір якого структуровано ієрархічним контрастним навчанням (вторинно R=3: явний доданок втрат L_V+L_C, але зважений не d_T, а учительським простором), і (б) через рівень-специфічний промпт. Отже R=4 — «за ціллю виводу», не «за декодуванням»; фіксую як застереження.
- **W=transfer** — знання переносяться з BFM (BioCLIP2 тощо) у LMM; перевірка на нових видах TerraIncognita з малою/нульовою кількістю зображень (Table 2, p. 6); 1-shot режим (§5.3, p. 6).
- **M=cross-modal-in-domain** — вхід зображення, мітки й запитання текстові, BFM-текстовий енкодер E_T(C) кодує назви міток (eq. 2); одна біологічна таксономія. Підказка індексу «image» — переведено в cross-modal-in-domain за конвенцією пакета (одна таксономія, текст + зображення).

## 4. Датасети й масштаб
| Колекція | L (листків) | Рівнів | N | Джерело |
|---|---|---|---|---|
| iNat21-Plant | 4 271 | 6 | — (1-shot тренування; §5.3, p. 6) | §5.1, p. 5 |
| iNat21-Animal | 5 388 | 6 | — | §5.1, p. 5 |
| TerraIncognita [8] (known / novel species) | — (Order/Family F1, повних міток для нових видів немає) | — | — | §5.1, p. 5; §5.2, p. 6 |
| ImageWikiQA [58] (супутня оцінка) | — | — | 1 000 train / 1 000 test зображень (probing) | §5.5, p. 8 |
**max_L:** 5 388 (iNat21-Animal, листки; §5.1, p. 5; L_unit: leaves; кількість усіх вузлів шести рівнів не надруковано).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| HCA / Acc_leaf: Qwen2.5-VL-3B base → RL → RL+TARA | 10.89 / 39.73 → 17.91 / 44.35 → 19.53 / 45.66 (+1.62 / +1.31) | iNat21-Plant | Table 1, p. 5 |
| HCA / Acc_leaf: Qwen2.5-VL-3B RL → RL+TARA | 21.99 / 46.25 → 24.02 / 49.16 (+2.03 / +2.91) | iNat21-Animal | Table 1, p. 5 |
| HCA: Qwen3-VL-2B base → RL → RL+TARA | 6.46 → 9.23 → 12.78 (+3.55) | iNat21-Plant | Table 1, p. 5 |
| POR / S-POR / TOR, Qwen3-VL-2B RL+TARA | 68.57 / 55.98 / 53.72 | iNat21-Plant | Table 1, p. 5 |
| Order F1 / Family F1, known species: RL → RL+TARA | 23.30 / 11.47 → 41.56 / 25.47 (+18.26 / +14.00) | TerraIncognita | Table 2, p. 6 |
| Order F1 / Family F1, novel species: RL → RL+TARA | 23.30 / 11.47 → 33.45 / 12.67 (+10.15 / +1.20) | TerraIncognita | Table 2, p. 6 |
| Шари вирівнювання: L_V@14 + L_C@28 (найкраще), HCA | 12.78 (vs 10.72 лише L_V@14) | iNat21-Plant | Table 3, p. 6 |
| ImageWikiQA acc: base → RL → RL+TARA | 46.60 → 48.70 → 51.40 | ImageWikiQA | Table 5, p. 7 |
Метрики визначено формально: HCA (eq. 4), Acc_leaf (eq. 5), POR (eq. 6), S-POR (eq. 7), TOR (eq. 8) — §5.2, p. 6.

## 6. Що бере огляд
- §10 (мультимодальність, hierarchy-aware VLM): спосіб «внести таксономію в LLM/LMM не промптом і не графом, а вирівнюванням проміжних представлень з учителем, чий простір уже ієрархічний» (BioCLIP2, hierarchical contrastive). Це третій канал поряд із графом над мітками (HGCLIP) і ієрархічними промптами (HAPrompts).
- §7.7 / T6: ⟨none, given, 4, transfer, cross-modal-in-domain⟩; генеративний режим, але закритий 4-варіантний VQA — важливе обмеження для XMC-масштабу (кандидатів на рівень = 4, обрані embedding-ом).
- §8.1 (ролі): ілюстрація R=4 «за ціллю» без структурного декодування — аргумент для уточнення Кодексу; вторинна R=3 через учительський простір.
- §8.4 / T8: втрата — косинусне вирівнювання (не d_T, не n_l), single-label по рівнях, max L 5 388, модальність image+text, метрика приросту HCA/Acc_leaf/POR/S-POR/TOR.
- §9 (хвіст): 1-shot + нові види (TerraIncognita novel) — перенос структури через BFM дає +10.15 Order F1 на нових видах, але лише +1.20 Family F1 — структура переноситься краще на грубих рівнях.
- §12 / T12: набір метрик ієрархічної узгодженості (HCA, POR, S-POR, TOR) з формулами — кандидати для T12; Acc_leaf як верхня межа HCA (p. 6).
- §13 (П4): перенос між таксономіями НЕ заявлено — узагальнення лише «within the tree of life» (§5.3, p. 7); обмеження: «More real-world classification tasks beyond…» (p. 8).

## 7. Цитати ≤15 слів
- «predicting consistent label paths from coarse to fine categories» (Abstract, p. 1)
- «the model must also recover the complete ancestral path» (§3.1, p. 3)
- «we construct four-choice VQA questions, which alleviate the challenges of open-set generation» (§3.1, p. 3)
- «gradients do not flow into y_img» (§4.1, p. 4)
- «regularizing intermediate representations is a broadly applicable approach» (§5.3, p. 7)

## 8. Розбіжності, застереження, зв'язки
- **R=4 vs 3:** індекс сам зазначає «R could also be coded 3 (alignment loss); coded 4 because the hierarchy is the prediction target». Механізм підтверджує: структурного декодування немає, шлях = набір порівневих 4-choice відповідей; таксономія входить у втрату лише опосередковано (учитель). Залишаю 4 за Кодексом з явним застереженням; для T8 «джерело штрафу» = учительський ембеддинг-простір, d_T — ні.
- **Закритий VQA:** автори визнають, що «four-choice VQA tasks are arguably easier than conventional hierarchical classification» (§3.1, p. 3) — компенсують SigLIP-дистракторами. Для XMC це означає, що L=5 388 — розмір таксономії, а не розмір простору рішення на кроці.
- **Текст vs таблиці:** §5.3 каже «results on iNat-Animal and iNat-Plant are summarized in Table 2», але ці результати в Table 1, а Table 2 — TerraIncognita (p. 5–6).
- **N:** кількість зображень iNat21 у тексті не надруковано; режим 1-shot (§5.3, p. 6), одна епоха (§5.1, p. 5).
- Зв'язки: [43] (tan2026llmbottleneck) — джерело формату 4-choice VQA і тези про LLM-вузьке місце; [49] — HCA/TOR-метрики (hierarchy-consistent prompt tuning для CLIP); [52] — POR; HGCLIP [30] і [29] — CLIP-лінія; BioCLIP2 [13] — учитель.
- Код: «Code is available at github.com/PKU-ICST-MIPL/TARA_CVPR2026» (Abstract, p. 1) → code_available=true.
