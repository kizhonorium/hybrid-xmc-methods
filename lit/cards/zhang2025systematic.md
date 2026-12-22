# zhang2025systematic — A Systematic Review on Long-Tailed Learning

**Бібл.:** Zhang C., Almpanidis G., Fan G., Deng B., Zhang Y., Liu J., Kamel A., Soda P., Gama J. A Systematic Review on Long-Tailed Learning. IEEE TNNLS 36(8), 2025, pp. 13670–13690. DOI 10.1109/TNNLS.2025.3539314 · arXiv 2408.00483 (v1, 1 Aug 2024) · статус: verified (Crossref)
**Повний текст:** прочитано повністю (lit/text/zhang2025systematic.txt, 2084 рядки; arXiv v1 — препринт версії «under revision at TNNLS»)

## 1. Проблема, яку розв'язує
Систематизувати довгохвосте навчання (long-tailed learning, LTL) — «особливий тип багатокласових незбалансованих даних з дуже великою кількістю хвостових класів, сукупний вплив яких значний» — у комп'ютерному зорі. Попередні огляди (Zhang et al. 2023 та ін.) уживають «конвенційну» тривимірну таксономію (ресемплінг/аугментація, перезважування втрат, перенос), яка, на думку авторів, не покриває весь процес навчання нейромережі. Пропонують нову таксономію з 8 категорій у 4 модулях, порівнюють LTL із класичним imbalance learning, дають критерії «що є довгим хвостом», зводять результати на бенчмарках і окреслюють напрями.

## 2. Метод (структура огляду)
- **Таксономія (Fig. 1–2, §2.2–§3):** чотири модулі за внутрішнім процесом навчання мережі — (1) передобробка даних → **data balancing** (ресемплінг, аугментація, генеративні моделі); (2) проєктування мережі → **neural architecture** (decoupled learning, multi-expert, дистиляція), **feature enrichment** (foundation models, CLIP/T2I), **logits adjustment** (калібрування логітів, margin), **loss function** (loss reweighting та інші втрати для embedding learning), **bells and whistles** (претренування/перенос, тренувальні прийоми); (3) **network optimization** (ребалансування ваг/градієнтів); (4) **post hoc processing** (калібрування впевненості, уточнення передбачень).
- **Порівняння з іншими оглядами (§2.2):** [30] = Zhang 2023 (3 категорії); [31] — data augmentation, resampling, cost-sensitive loss, multiple experts, transfer; [32] — data processing, cost-sensitive weighting, decoupled learning, other. Відмінності: «loss reweighting» не покриває інших втрат; попередні не систематизують logit adjustment; ребалансування градієнтів винесено в оптимізацію.
- **LTL vs imbalance learning (§4):** imbalance learning працює з реляційними/табличними даними, де ознаки вже є; LTL — з зображеннями, де потрібне представлення (архітектура, збагачення ознак, логіти); порівняно data balancing, втрати/cost-sensitive, multi-expert/ensemble в обох.
- **Що таке довгий хвіст (§5.2):** три критерії: (i) дуже багато хвостових класів (не 2–3 як у imbalanced data); (ii) частота спадає експоненційно від голови до хвоста, а всередині хвоста — полога крива; (iii) сукупний вплив хвоста значний (напр., 60 % або 20 % від голови); зіставлення з Pareto-розподілом (survival function, DPIV) на iNaturalist і LVIS.
- **Емпірика (§6, Table 3–5):** зведені результати на CIFAR-100-LT (IR 100/50), ImageNet-LT (Many/Medium/Few), Places-LT, iNaturalist 2018; детекція на LVIS.
- **Напрями (§7):** federated LTL, LT out-of-distribution detection, active learning, class-incremental, adversarial robustness, різноманітні застосування (дефекти, дистанційне зондування).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| n/a (огляд) | n/a | n/a | n/a (вісь W: data balancing / loss reweighting / logit adjustment / transfer) | n/a (image; відео; табличні — лише в §4) | stated |
Не метод. Для T4/T5: осі — 8 категорій × 4 модулі; одномітковий (multi-label — 3 згадки: [197] імбаланс у multi-label DL, ref. [100] long-tailed multi-label visual recognition); ієрархія міток — не вісь (слово «hierarchical» лише в назвах методів: ієрархічна стратегія класифікації coarse→fine, AHR-loss); XMC/extreme classification — 0 згадок; текст/NLP — 0 (лише текстові ознаки CLIP/T2I для збагачення); модальність — зображення (+відео, детекція, сегментація; табличні дані як контраст у §4).

## 4. Датасети й масштаб
| Колекція | Класи | Джерело |
|---|---|---|
| CIFAR-100-LT (IR = 100, 50) | 100 | Table 3, §6 |
| ImageNet-LT (Many / Medium / Few) | 1 000 | Table 3 |
| Places-LT | 365 | Table 3 |
| iNaturalist 2018 | (8 142 — число в цьому тексті не надруковано в прочитаних фрагментах) | Table 4 |
| LVIS (детекція) | — | Table 5 |
**max_L:** null — кількості класів у прочитаних фрагментах не надруковано; огляд не про масштаб міток (візуальні бенчмарки ≤ ~10^4 класів).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Overall accuracy (TCR Loss, ResNet-50, 90 епох) | 48.0 | ImageNet-LT | Table 3 (перший рядок) |
| Джерела | 226 пронумерованих посилань (arXiv v1); Crossref для TNNLS-версії — 192 | — | REFERENCES |
| Найпізніший рік у джерелах | 2024 (37 посилань), 2023 (53) | — | REFERENCES |
Метрики огляду: top-1 accuracy (overall), accuracy по підмножинах Many/Medium/Few (ImageNet-LT) — бачать рідкісність лише через явне розбиття класів на групи за частотою; відстань у дереві — ні; mAP для детекції.

## 6. Що бере огляд
- **§4 (наявні огляди, T4/T5):** найсвіжіший рецензований огляд осі «хвіст»; 8-вимірна таксономія; явне розмежування LTL ↔ imbalance learning; НЕ покриває XMC, мультиміткову постановку (маргінально), ієрархію міток, текст — обґрунтування прогалини.
- **§9 (хвіст):** словник механізмів W для XMC — «logit adjustment / margin» ↔ propensity-подібні поправки; «loss reweighting» ↔ reweighting; «data balancing / generative augmentation» ↔ augmentation; «bells and whistles: pre-training and transfer» ↔ transfer; «feature enrichment via foundation models» ↔ label-features / transfer.
- **§3.3 (постановка):** три критерії довгого хвоста (§5.2) як формальний тест, чи є колекція «довгохвостою», а не просто незбалансованою — застосовно до CPV/ДК 021:2015 (кількість хвостових класів, експоненційний спад, сукупна вага хвоста).

## 7. Цитати ≤15 слів
- «Long-tailed data is a special type of multi-class imbalanced data» — Abstract.
- «we present a comprehensive survey of latest advances in long-tailed visual learning» — Abstract.
- «long-tailed learning often handles image data» — §4.
- «long-tailed data must be class-imbalanced data, but class-imbalanced data is not necessarily long-tailed data» — §5.2.

## 8. Розбіжності, застереження, зв'язки
- Читано arXiv v1 (серпень 2024), а не фінальну TNNLS-версію (серпень 2025): нумерація секцій/таблиць і кількість посилань (226 vs 192 у Crossref) можуть відрізнятися; межа літератури ≈ 2024.
- Індексна нотатка «одномітковий, візуальний, без ієрархії/масштабу» підтверджена повним текстом (multi-label — 3 принагідні згадки; hierarchical — лише як назва прийому; extreme — 0).
- Термінологія: «logits adjustment» тут — окрема категорія (калібрування логітів + margin), відмінна від «loss function»; для нашої T6/W це один клас reweighting/propensity.
- Зв'язки: zhang2023deep ([30], тривимірна таксономія, яку цей огляд критикує); для XMC-версій тих самих механізмів — jain2016extreme (propensity), schultheis2023generalized (пост-хок, аналог «post hoc processing»).

---
## Сайдкар: `lit/cards/zhang2025systematic.json`
