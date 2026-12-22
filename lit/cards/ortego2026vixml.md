# ortego2026vixml — Large Language Models Meet Extreme Multi-label Classification: Scaling and Multi-modal Framework (ViXML)

**Бібл.:** Ortego D., Rodríguez M., Almagro M., Dahiya K., Jiménez D., SanMiguel J. C. Large Language Models Meet Extreme Multi-label Classification: Scaling and Multi-modal Framework. AAAI 2026, 40(29), pp. 24630–24638. DOI 10.1609/aaai.v40i29.39647 · arXiv 2511.13189 · статус: verified (crossref)
**Повний текст:** прочитано повністю (arXiv v1 з додатком, `lit/text/ortego2026vixml.txt`, 89 K симв.; читано анотацію, §3–4, дод. A, B, E, H, таблиці 1–14)

## 1. Проблема, яку розв'язує
Два важелі для XMC у постановці «максимальний скалярний добуток» (maximum inner product search, MIPS) між вбудованнями запитів і міток: (1) заміна малих encoder-only енкодерів (DistilBERT 66M) на decoder-only LLM до 7B параметрів («dual-decoder learning»); (2) додавання зображень до текстових запитів і міток без зростання довжини послідовності. Прикладна область — рекомендація «товар→товар» на Amazon-наборах.

## 2. Метод
ViXML (Vision-enhanced eXtreme Multi-label Learning) — двоенкодерний (Siamese) XMC, у якому заморожена візуальна фундаментальна модель g_φ (ViT-32 або SigLIP2-so400m, 1.14B) дає одне вбудовання на зображення; лінійний шар w_ψ проєктує його у простір токенів тексту, і ці «візуальні токени» конкатенуються з токенами тексту (енкодери: E'ᵢ = Vᵢ ⊕ Eᵢ, ур. 3; декодери: структурований промпт T ⊕ E ⊕ I ⊕ V ⊕ e_EOS, ур. 4). Далі — стандартне контрастне навчання з triplet-loss (ур. 2) і жорстким негативним майнінгом NGAME; базовий метод — PRIME (прототипи міток + центроїди). Вивід — MIPS запит→мітки, ембеддинги міток обчислені заздалегідь; додатково — retrieval-augmented inference по вбудованнях тренувальних запитів (дод. E). Гібридизовано: двоенкодерне вбудовування/MIPS + нейронний енкодер (BERT-родина або LLM-декодер з LoRA) + заморожена візуальна модель. Розбиття простору міток відсутнє; кластеризація в NGAME стосується ЗАПИТІВ (формування батчів), а не міток (дод. A).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | label-features | cross-modal-in-domain | inferred |

- **P=none:** «pose XMC as a maximum inner product search between embeddings» (§1, §3.1); жодного індексу над мітками, що навчався б чи гейтував класифікатори — чистий dual-encoder з MIPS, що за рубрикою є P=none. Кластеризація у NGAME-майнінгу — instance-partition (запити), дод. A.
- **G=none:** у тексті 0 входжень «hierarch», «taxonom», «label tree», «partition» (перевірено grep по всьому файлу); єдине «cluster» — кластеризація запитів у NGAME (дод. A).
- **R=0:** структура над мітками не використовується ні в навчанні, ні у виводі.
- **W=label-features:** мітки мають текстовий опис l_r та візуальні метадані a_r (§3.1); саме збагачення представлень міток дає приріст PSP@1 (напр., 46.22 проти 40.62 у MOGIC на LF-AmazonTitles-131K, Table 7). Стаття не позиціонує це як механізм хвоста — кодування за механізмом, а не за декларацією. Зауважено, що retrieval-augmented inference шкодить PSP@1, «promotes its inherent bias towards head labels» (дод. E).
- **M=cross-modal-in-domain:** запити й мітки — товари однієї таксономічно нерозміченої області (Amazon), обидва мають текст + до 3 зображень (§4.1, Table 8: 95–99 % міток із зображеннями).

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| LF-AmazonTitles-131K (+images) | 131.1K | 294.8K | Table 8 (дод. A) |
| LF-Amazon-131K (+images) | 131.1K | 294.8K | Table 8 |
| MM-AmazonTitles-300K | 303.3K | 586.8K | Table 8 |
| LF-AmazonTitles-1.3M (+images) | 1.3M | 2.2M | Table 8 |

Значення в Table 8 надруковані заокруглено («131.1K», «303.3K», «1.3M»); точні числа в цій статті не наведено. Частка запитів із зображеннями: 79.45 % (131K), 99.58 % (300K), 99.01 % (1.3M), Table 8. Три набори зображень — власне розширення авторів із Amazon Reviews (Hou et al. 2024), §4.1.
**max_L:** 1.3M (LF-AmazonTitles-1.3M, Table 8; заокруглене надруковане значення).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / PSP@1 ViXML (dual-decoder + PRIME) | 53.08 / 46.22 | LF-AmazonTitles-131K | Table 7 |
| P@1 / PSP@1 попередній SOTA (MOGIC) | 47.01 / 40.62 | LF-AmazonTitles-131K | Table 7 |
| P@1 / PSP@1 ViXML | 57.37 / 36.12 | MM-AmazonTitles-300K | Table 7 |
| P@1 MUFIN | 52.30 | MM-AmazonTitles-300K | Table 7 (за Mittal et al. 2022) |
| P@1 / PSP@1 ViXML | 67.83 / 35.40 | LF-AmazonTitles-1.3M | Table 7 |
| P@1 PRIME (кращий текстовий) | 59.62 | LF-AmazonTitles-1.3M | Table 7 |
| P@1 / PSP@1 ViXML | 55.57 / 47.41 | LF-Amazon-131K | Table 7 |
| Приріст P@1 над найкращим попереднім | від +5.07 до +8.21 п. | усі 4 | §4.5 |
| Text-only DistilBERT → ViXML DistilBERT, P@1 | 44.86 → 49.55 | LF-AmazonTitles-131K | Table 1 / Table 3 |
| Text-only Qwen2.5-7B, P@1 | 48.06 | LF-AmazonTitles-131K | Table 1 |
| MUFIN(late fusion)+PRIME+ViT-32 vs ViXML+PRIME+ViT-32, P@1 | 52.62 vs 53.30 | MM-AmazonTitles-300K | Table 4 |
| ViXML+PRIME+SigLIP2, P@1 | 55.03 | MM-AmazonTitles-300K | Table 4 |
| Кількість зображень 0→1→3, P@1 | 52.40 → 54.51 → 55.03 | MM-AmazonTitles-300K | Table 10 |
| Off-the-shelf MoCa (VLM-ембеддер), P@1 | 25.67 | LF-AmazonTitles-131K | Table 2 |

Складність/вартість: енкодери — 300 епох (150 з ViXML), декодери — 30 (40 для 1.3M), дод. A; DistilBERT-ViXML на LF-AmazonTitles-1.3M ≈ 4.3 год проти 178 год для Qwen2.5-3B (дод. A); ViXML додає 15–17 % до часу навчання декодерів (§4.3); усі експерименти на одному 80 GB H100 (дод. A); латентність запиту Qwen2.5-3B 1.27 мс, кодування зображення SigLIP2 4.28 мс (дод. G, рядки 750–751 тексту).

## 6. Що бере огляд
- **§7.6 (двоенкодери)** і **§7.7 (LLM)**: dual-decoder learning як масштабування двоенкодерного XMC до 7B; текстовий LLM 3B перевершує BERT-енкодери на всіх 4 наборах (Table 1).
- **§10 (мультимодальність)**: одна ембеддинг-токен на зображення + рання фузія; «an image is worth billions of parameters» — ViXML з DistilBERT (66M) б'є текстовий 3B-декодер у більшості випадків (§4.3, Table 3 vs Table 1); порівняння ранньої (ViXML) і пізньої (MUFIN) фузії при однаковому XMC-методі (Table 4). Теза огляду: модальність — вісь, ортогональна масштабу моделі.
- **§11.2 (колекції)**: три нові мультимодальні розширення LF-Amazon-наборів (Table 8) — T10.
- **§13**: обмеження — деградація при відсутності зображень, відсутність zero-shot, task-specific embeddings (дод. H).
- Таблиці: **T6** (⟨none, none, 0, label-features, cross-modal-in-domain⟩, max L 1.3M), **T7** (епохи/години/латентність), **T10**, **T13** (P@1 MUFIN 52.30 у Table 7 збігається з Table 2 у mittal2022mufin).

## 7. Цитати ≤15 слів
- «an image is worth billions of parameters» — Abstract.
- «ViXML with small encoders outperforms text-only decoder in most cases» — Abstract.
- «we assume shared label spaces between training and test phases» — дод. H, Limitations.
- «promotes its inherent bias towards head labels» — дод. E (про retrieval-augmented inference і PSP@1).

## 8. Розбіжності, застереження, зв'язки
- Конфлікт підказок індексу (multimodal: P=learned-index/R=1; xmc-dense-llm: P=none/R=0) розв'язано на користь none/0: MIPS тут — сам механізм передбачення, а не окремий індекс, що гейтує класифікатори (на відміну від MUFIN, де ANNS-шортліст живить OvA-класифікатори).
- max_L в індексі був null; у статті надруковано «1.3M» (Table 8) — використано заокруглене значення; точну кількість міток LF-AmazonTitles-1.3M ця стаття не друкує.
- Для чесного порівняння з MUFIN автори самі визнають обмеження (різні стадії навчання, кількість зображень) і роблять паритетне порівняння на PRIME (Table 4).
- MOGIC дає +0.88 PSP@1 над ViXML на 1.3M, але −16.88 P@1 (§4.5) — приклад незбалансованості head/tail-метрик для §12.
- Зв'язки: mittal2022mufin (базова точка, MM-AmazonTitles-300K), PRIME (Dahiya, Ortego, Jiménez 2025) — базовий метод, NGAME — негативний майнінг.
