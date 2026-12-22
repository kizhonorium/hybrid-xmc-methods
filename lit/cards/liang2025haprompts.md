# liang2025haprompts — HAPrompts: ієрархічно-обізнані мовні промпти для LLM → текстові класифікатори CLIP («кращі помилки» у zero-shot)

**Бібл.:** Liang T., Davis J. Making Better Mistakes in CLIP-Based Zero-Shot Classification with Hierarchy-Aware Language Prompts. arXiv:2503.02248v1 (4 Mar 2025), 20 с. DOI: — · статус: verified (arxiv-api, за індексом); публікація поза arXiv на 2026-09 не встановлена
**Повний текст:** прочитано повністю (анотація, §1–5, Табл. 1–5, дод. 7 з Табл. 6–8)

## 1. Проблема, яку розв'язує
Zero-shot класифікація CLIP із LLM-згенерованими описами класів (CuPL, VCD, HIE) оптимізує лише точність; автори переносять ціль «making better mistakes» (Bertinetto 2020, [3]) у zero-shot режим: серйозність помилки — ієрархічна відстань між передбаченням і істиною у заданій ієрархії міток (§1, p. 2). Мотивація: CLIP, навчений на текстових описах, робить менш серйозні помилки, ніж ViT, навчений на ImageNet з one-hot мітками (Fig. 2, p. 2).

## 2. Метод
Повністю training-free: CLIP ViT-L/14@336px (обидва енкодери заморожені; §3.1, p. 4; §4, p. 6). Для кожного листкового класу y_k заданої ієрархії формуються **мовні промпти до LLM** двох типів (§3.2, pp. 4–5): (1) *порівняльні* — з листковими сусідами (P^LP) і з сусідами на рівні предків (P^AP): «What does {query class} (a type of {ancestor class}) look like?», «Describe a picture of …», «What are the unique characteristics of …»; ієрархічно далекі листки порівнюються через їхнього предка («cleaver vs power tool», p. 5); (2) *шляхові* (P^G) — ті самі три шаблони для кожної пари «листок–некореневий предок» уздовж шляху. P_{y_k} = P^LP ∪ P^AP ∪ P^G (eq. 2, p. 5) подається до ChatGPT (gpt-3.5-turbo-0125), відповіді («image prompts») кодуються текстовим енкодером, L2-нормуються й усереднюються в один вектор класу — ансамбль у просторі ембеддингів, як у CLIP (§3.1, p. 4). Вивід — звичайний zero-shot argmax на рівні листків. Ієрархія входить лише в конструкцію промптів і в метрики. У сенсі рубрики: CLIP (двоенкодер) + LLM-генерація ознак міток; явного індексу/дерева як обчислювального компонента немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 0 | label-features | cross-modal-in-domain | stated (R, W) / inferred (P, G, M) |
- **P=none** — усі листки оцінюються одним косинусним добутком; розбиття міток немає.
- **G=given-taxonomy** — ієрархії датасетів беруться зовні (ImageNet — з WordNet, висота 13; SUN-324 — SUN-397 без 73 листків із кількома батьками; §4, p. 5; Table 1, p. 5); авторська альтернатива HieT явно «label hierarchy is given to HIE» (§4, p. 6).
- **R=0** — «Our approach is training-free» (§1, p. 2): жодного навчання; ієрархія використовується поза навчанням — у промптах (ознаки міток) і в метриках Severity/HD@1. Збігається з підказкою індексу.
- **W=label-features** — класифікатори = LLM-описи класів, збагачені ієрархічними підказками; хвіст не розглядається.
- **M=cross-modal-in-domain** — зображення + текстові описи класів у спільному просторі CLIP, одна ієрархія на датасет. Підказка індексу «image+text (CLIP)» → cross-modal-in-domain за конвенцією пакета.

## 4. Датасети й масштаб
| Колекція | Висота ієрархії | L (листків) | N (val / test) | Джерело |
|---|---|---|---|---|
| Food-101 | 4 | 101 | 25 250 / 25 250 | Table 1, p. 5 |
| UCF-101 | 3 | 101 | 9 537 / 3 783 | Table 1, p. 5 |
| CUB-200 | 3 | 200 | 4 000 / 5 794 | Table 1, p. 5 |
| SUN-324 | 4 | 324 | 8 100 / 16 200 | Table 1, p. 5 |
| ImageNet-1k (без 'sunglass', 'projectile') | 13 | 998 | 24 950 / 24 950 | Table 1, p. 5 |
**max_L:** 998 (ImageNet-1k, Table 1, p. 5; L_unit: leaves; висота ієрархії 13).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Top1 / Severity / HD@1, HAPrompts (CLIP 76.58 / 5.46 / 1.28; CRM 76.46 / 5.39 / 1.27; CuPL 76.53 / 5.42 / 1.27; HieC 68.46 / 7.11 / 2.24) | 77.12 % / 5.38 / 1.23 | ImageNet-1k | Table 3, p. 7 |
| Top1 / Severity / HD@1, HAPrompts (CLIP 77.50 / 1.59 / 0.36) | 79.78 % / 1.59 / 0.32 | UCF-101 | Table 3, p. 7 |
| Top1 / Severity / HD@1, HAPrompts (CuPL 66.98 / 1.21 / 0.40) | 66.90 % / 1.19 / 0.40 | CUB-200 | Table 3, p. 7 |
| Top1 / Severity / HD@1, HAPrompts (CuPL 73.17 / 1.54 / 0.41) | 74.78 % / 1.55 / 0.39 | SUN-324 | Table 3, p. 7 |
| Top1 / Severity / HD@1, HAPrompts (CLIP 93.86 / 2.45 / 0.15) | 93.86 % / 2.42 / 0.15 | Food-101 | Table 3, p. 7 |
| Середнє по 5 датасетах: Top1 / Severity / HD@1 (CLIP 76.19 / 2.48 / 0.55; CuPL 77.51 / 2.45 / 0.53; HieT 73.51 / 2.95 / 0.79) | 78.49 % / 2.43 / 0.50 | 5 датасетів | Table 3, p. 7 |
| Перенос промптів на інші LLM: Top1 ChatGPT / Claude / Gemini | 77.12 / 76.45 / 76.95 % | ImageNet-1k | Table 5, p. 8 |
| Абляція: лише P^G → P^LP ∪ P^G, Top1 / Severity / HD@1 | 74.32 / 2.49 / 0.59 → 77.21 / 2.42 / 0.53 | (Table 8) | Table 8, p. 13 |
Визначення: Severity — середня ієрархічна відстань по хибних передбаченнях; HD@1 — по всіх; відстань = висота LCA (§4, p. 6).

## 6. Що бере огляд
- §10 (мультимодальність): другий канал внесення таксономії у VLM — **через LLM-згенеровані описи міток** (структура → текст → ознаки міток), без жодного навчання; протилежний полюс до HGCLIP (граф у навчанні) і TARA (вирівнювання представлень).
- §7.5 / T6: ⟨none, given, 0, label-features, cross-modal-in-domain⟩; hybrid=false (CLIP + LLM, без індексу); single-label; max L = 998.
- §8.6 (імпліцитна ієрархія): доказ, що CLIP «implicitly captures the hierarchical semantic relationships» (Abstract) — Fig. 2 (p. 2) проти ViT-from-scratch; ієрархію можна використати post-hoc.
- §12 / T12: метрики «кращих помилок» (Severity, HD@1 = LCA-висота) — приклад d_T у метриці за відсутності d_T у навчанні; демонструє, що Top1 і Severity можуть розходитись (HIE: Top1 −8 п.п., Severity +1.7 на ImageNet).
- §13 (П4): перенос між таксономіями не заявлено; заявлено перенос між LLM (Table 5) і датасет-агностичність промптів.
- T10: висоти ієрархій 3–13; ImageNet-1k = 998 листків після чищення.

## 7. Цитати ≤15 слів
- «our work focuses on "making better mistakes"» (Abstract, p. 1)
- «Our approach is training-free» (§1, p. 2)
- «Our language prompts are dataset-agnostic» (§1, p. 2)
- «the height of their lowest common ancestor in the hierarchy» (§4, p. 6)
- «Our approach reaches the best HD@1 on all five datasets» (§4.1, p. 6)

## 8. Розбіжності, застереження, зв'язки
- **Висота ImageNet:** тут 13 (Table 1, p. 5) — у xu2024benchmarking WordNet-ієрархія ImageNet сягає рівня 17 (Fig. 3, p. 5 там); різні конструкції ієрархії → числа Severity між статтями не порівнянні.
- **Top1 vs Severity:** на Food-101 і CUB-200 HAPrompts поступається найкращому Top1 «less than 0.1 %», на UCF-101/SUN-324 — Severity гірша на 0.02/0.01 (§4.1, p. 6); HD@1 найкращий усюди.
- **uses_tree_distance=false** для навчання (немає навчання), але d_T = LCA-висота є в метриках — позначено в JSON notes.
- HIE (HieC) — навчена k-means ієрархія з LLM-ембеддингів; авторський варіант HieT з заданою ієрархією — прямий A/B «learned vs given» у zero-shot: HieT ≈ HieC (73.51 vs 73.14 Top1, Table 3), обидва гірші за CLIP-базу.
- Зв'язки: CRM [17] (умовний ризик на виводі, R=4-лінія); Bertinetto [3] (HXE/soft labels); CuPL/VCD — LLM-описи без ієрархії; BioCLIP/K-LITE — ієрархія на етапі претренування.
- Код: «Our code and LLM-generated image prompts: github.com/ltong1130ztr/HAPrompts» (Abstract, p. 1) → code_available=true.
