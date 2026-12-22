# ji2023hierverb — HierVerb: ієрархічні вербалізатори для few-shot HTC (порівневий prompt + ланцюг обмежень + плоска ієрархічна контрастивна втрата)

**Бібл.:** Ji K., Lian Y., Gao J., Wang B. Hierarchical Verbalizer for Few-Shot Hierarchical Text Classification. ACL 2023 (Long), pp. 2918–2933. DOI: 10.18653/v1/2023.acl-long.164 · arXiv: 2305.16885 · статус: verified (Crossref)
**Повний текст:** прочитано повністю (arXiv v1, 26 May 2023; сторінки за arXiv-розміткою, посилання — на таблиці/секції).

## 1. Проблема, яку розв'язує
HTC «suffers a poor performance especially when low-resource or few-shot settings are considered» (Abstract); попередні моделі з графовими енкодерами (HiAGM, HGCLR) у few-shot режимі «harms» узагальнення PLM (§1), а стандартний K-shot не визначений для мультишляхових ієрархій. Автори: (1) визначають **шляхове K-shot** (K прикладів на кожен листковий шлях, жадібне семплювання — Algorithm 1, §3.2) і **шляхові метрики** P-Micro/P-Macro-F1 (шлях зараховується лише цілком); (2) пропонують HierVerb.

## 2. Метод
Prompt-шаблон «[CLS] It was 1 level:[MASK] 2 level:[MASK] … D level:[MASK]. x» — по одному [MASK] на рівень ієрархії (eq. 1, §4.1); BERT-енкодер; для кожного рівня d — свій **вербалізатор** V_d (матриця W_d, ініціалізована середнім вкладень токенів імен міток рівня, §4.1), що дає P(y_d | x, d) (eq. 3); BCE/CE per рівень (single-path: CE, multi-path: BCE; eq. 4–7). **Ланцюг обмежень (HCC, §4.2):** знизу вгору ймовірність батька змішується з сумою ймовірностей дітей, p̃ᵈ = (1−β)pᵈ + β Σ_{children} pᵈ⁺¹ (eq. 9) — і на p̃ обчислюється додаткова втрата L_HCC (eq. 10). **Плоска ієрархічна контрастивна втрата (FHC, §4.3):** SimCSE-подібна (два проходи енкодера), матриця «спільна мітка на рівні d» M_d(a,b) (eq. 11), сума по рівнях із вагою, що зростає з глибиною d (α «controls the relative penalty importance of different layers», eq. 12) — «assigns more weight to the contrastive loss of the lower layer». Разом: L = L_C + λ₁L_HCC + λ₂L_FHC (eq. 13, §4.4). На виводі — порівневі вербалізатори (без графового енкодера). Гібридизації в сенсі рубрики немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | label-features | text | stated (G, M) / inferred (P, R, W) |
- **P=none** — вербалізатор кожного рівня покриває ВСІ мітки рівня; розбиття простору міток немає.
- **G=given-taxonomy** — дерево H задане (WOS, DBpedia, RCV1-V2; Table 1, §5); батьківсько-дочірнє відображення M_d (eq. 8) береться з нього.
- **R=3** (головна) — два явні структурно-зважені доданки: L_HCC (штраф на узгодженість батько–діти через пропагацію eq. 9–10) і L_FHC (порівнево-зважена контрастивна, eq. 12). **Вторинно R=2:** порівнева факторизація L_C (один [MASK] на рівень = level-constrained prediction, успадковано від HPT). Застереження: за абляцією (Table 4) саме порівнева факторизація дає основний ефект, а HCC+FHC — малий (див. §8).
- **W=label-features** — вербалізатори ініціалізуються вкладеннями ТОКЕНІВ ІМЕН міток (§4.1) і працюють через MLM-голову PLM; це і є механізм, що робить K≤4 можливим; підтвердження від протилежного: RCV1-V2 «provides no label name which has a negative effect» (§5.3). Альтернативне прочитання — «transfer» (перенесення знань PLM через prompt). Підказка індексу «few-shot prompt learning with hierarchical verbalizers» — нестандартна, зведено до label-features.
- **M=text** — WOS, DBpedia, RCV1-V2.

## 4. Датасети й масштаб
| Колекція | Рівні (L1/L2/L3/L4) | L (усі вузли) | Глибина | N документів | Джерело |
|---|---|---|---|---|---|
| WOS | 7 / 134 | 141 | 2 | 46 985 | Table 1, §5 |
| DBpedia | 9 / 70 / 219 | 298 | 3 | 381 025 | Table 1, §5 |
| RCV1-V2 | 4 / 55 / 43 / 1 | 103 | 4 | 804 410 | Table 1, §5 |
**max_L:** 298 (DBpedia, Table 1 — сума 9+70+219, обчислена; L_unit: усі вузли). Few-shot: K ∈ {1,2,4,8,16} прикладів на листковий шлях (§5).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція / K | Адреса |
|---|---|---|---|
| Micro / Macro-F1, HierVerb vs HPT | 58.95 / 44.96 vs 50.05 / 25.69 | WOS, K=1 | Table 2 |
| Micro / Macro-F1, HierVerb vs HPT | 72.58 / 63.12 vs 65.57 / 45.89 | WOS, K=4 | Table 2 |
| Micro / Macro-F1, HierVerb vs HPT | 80.93 / 73.80 vs 79.85 / 72.02 | WOS, K=16 | Table 2 |
| Micro / Macro-F1, HierVerb vs HPT | 91.81 / 85.32 vs 72.52 / 31.01 | DBpedia, K=1 | Table 2 |
| Micro / Macro-F1, HierVerb vs HPT | 40.95 / 4.87 vs 27.70 / 3.35 | RCV1-V2, K=1 | Table 2 |
| Micro / Macro-F1, HierVerb vs HPT | 65.50 / 35.10 vs 65.73 / 36.34 | RCV1-V2, K=16 | Table 2 |
| Абсолютний приріст над найкращим бейзлайном, K=1/2/4 | Micro +8.9 / +9.18 / +6.91; Macro +19.27 / +18.3 / +16.87 | WOS | §5.2 (текст) |
| P-Micro / P-Macro-F1 (шляхові), HierVerb vs HPT | 39.77 / 37.24 vs 19.97 / 17.47 | WOS, K=1 | Table 3 |
| Абляція, Micro/Macro: повна → −FHC → −HCC → −(HCC+FHC) → −multi-verb | 72.58/63.12 → 72.51/62.70 → 72.05/62.52 → 72.22/62.22 → 69.58/58.83 | WOS, K=4 | Table 4 |
| Full-shot, HierVerb vs HPT vs HGCLR | 87.00/81.57 vs 87.10/81.44 vs 87.08/81.11 | WOS | Table 6 |
| bert-large, K=1, HierVerb vs HPT | 61.29/47.70 vs 49.75/19.78 | WOS | Table 5 |
Усі числа — середнє за 3 seed'ами зі std (Table 2, підпис).

## 6. Що бере огляд
- §8.4 / T8: форма втрати — **контрастивна (порівнево-зважена) + узгоджувальна (ланцюг батько–діти) + порівнева CE/BCE**; джерело штрафу — рівень (вага ↑ з глибиною) і ребра батько–дитина (пропагація); d_T у втраті — ні; nₗ — ні (частота входить лише у протокол семплювання K-shot, не у втрату); multi-label (RCV1-V2 multi-path); max L = 298; partition — ні; текст; метрика приросту — Micro/Macro-F1 та шляхові P-/C-F1.
- §9 (хвіст): few-shot по шляхах = режим, де КОЖНА мітка рідкісна; приріст Macro-F1 +16.9…+19.3 при K≤4 і ≈0 при full-shot (Table 6) — свідчення, що «ієрархічний prompt + імена міток» є механізмом хвоста при L≈10²–10³, але ефект зникає з даними. Разом із kim2024/wang2024hiadv/yan2023 — блок «задана таксономія як механізм хвоста при L≤10⁴».
- §12.5 / T12: два сімейства ієрархічних метрик — C-Micro/C-Macro (з yu2022seq2tree: вузол зараховується лише з передбаченими предками) і власні P-Micro/P-Macro (цілий шлях); показують, що плоскі F1 приховують неузгодженість (HGCLR при K=1: Micro 9.77, P-Micro 0.0).
- §11 / T10: WOS 141/2, DBpedia 298/3, RCV1-V2 103/4 (Table 1).

## 7. Цитати ≤15 слів
- «we define a path-based few-shot setting and establish a strict path-based evaluation metric» (Abstract)
- «learning vectors as verbalizers constrained by hierarchical structure and hierarchical contrastive learning» (Abstract)
- «the contrastive loss of the lower layer whose d value is larger» (§4.3)
- «provides no label name which has a negative effect» (§5.3, про RCV1-V2)

## 8. Розбіжності, застереження, зв'язки
- **R:** індекс — 3; підтверджую як головне, але фіксую R=2-компонент (порівнева факторизація через один [MASK] на рівень, від HPT). Абляція Table 4 показує, що видалення HCC+FHC коштує лише 0.36–0.9 Macro-F1 (K=4: 63.12→62.22; K=2: 54.04→53.47), тоді як видалення мульти-вербалізатора — 4.3–4.7 Macro-F1 (K=4: →58.83; K=2: →49.33). Тобто емпірично «носій» ефекту — R=2-факторизація + label-features, а не R=3-доданки. Для T8 це важливе застереження про приріст саме від втрати.
- **W:** підказка індексу нестандартна («few-shot prompt learning…»); зведено до label-features (імена міток у вербалізаторах); transfer — вторинне.
- Приріст над HPT зникає при K=16 на RCV1-V2 (35.10 vs 36.34 Macro) і при full-shot на WOS (81.57 vs 81.44) — метод спеціалізований на K≤8.
- Std у Table 2 великі при K=1 (напр., BERT ±20.85) — нестабільність few-shot протоколу; T13.
- max_L=298 — обчислено як сума рівнів DBpedia (Table 1 не друкує загальну суму).
- Код і few-shot-набори: https://github.com/1KE-JI/HierVerb (§1) → code_available=true.
- Зв'язки: HPT (Wang 2022b) — базовий порівневий prompt; HGCLR (wang2022incorporating) — бейзлайн, що при K≤2 провалюється (Macro <1); C-метрики — з yu2022seq2tree.
