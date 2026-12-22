# jain2023renee — Renee: наскрізне навчання енкодера з ПОВНИМ OvA-шаром на ~10^6 міток (системні оптимізації замість дерева)

**Бібл.:** Jain V., Prakash J., Saini D., Jiao J., Ramjee R., Varma M. Renee: End-to-end training of extreme classification models. MLSys 2023 (Proceedings of Machine Learning and Systems 5), pp. 646–665, опубл. 2023-03-18 (facts:r2-normative-metrics — MLSys page meta) · DOI/arXiv: не знайдено · статус: verified (publisher page; index _status agent-only)
**Повний текст:** недоступний (немає lit/text/jain2023renee.txt і PDF у lit/pdf; картка — з індексу lit/index.json [abstract, description_uk, notes], facts/r2-normative-metrics.json і вторинних чисел у картці kharbanda2024gandalf).

## 1. Проблема, яку розв'язує
Консенсус XMC 2018–2022: енкодер + повний OvA-класифікатор на 10^6 міток «не можна» навчити наскрізно, тому потрібні модульні конвеєри (дерева/кластери міток, ANN-шортлисти, окремі етапи: X-Transformer, SiameseXML, NGAME). Renee стверджує зворотне: «contrary to the modular-training consensus, an encoder plus a full one-vs-all classifier can be trained end-to-end at extreme scale if systems bottlenecks are removed» (index: abstract).

## 2. Метод (за анотацією індексу)
Енкодер (трансформер) + повний лінійний OvA-шар L×d, навчені спільно наскрізно; вузькі місця — пам'ять GPU і обчислення для градієнтів OvA-шару — усуваються системними оптимізаціями (за index: description_uk — «пам'ять, розріджені градієнти»), що «speed training by over an order of magnitude» і дають SOTA-точність на стандартних XC-бенчмарках (index: abstract). Рубрична гібридизація ВІДСУТНЯ: жодного дерева/кластерів/ANN у навчанні; це «нульова» точка таксономії (P=none, R=0), яка «змушує обґрунтовувати, коли розбиття міток справді потрібне» (index: description_uk). У Gandalf (kharbanda2024gandalf) Renee фігурує як хост «NGAME + Renee» — тобто ініціалізація/бутстрап від NGAME-енкодера з наступним наскрізним OvA-донавчанням (kharbanda2024gandalf, Table 3, p. 6 — назва конфігурації; механізм бутстрапу за текстом Renee не перевірено).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | label-features (попередньо) | text | inferred (анотація) |
- **P=none** — повний OvA-шар над усіма мітками; жодного розбиття (index: abstract).
- **G=none** — жодної таксономії чи навченої структури міток.
- **R=0** — структура відсутня; єдина «структура» — системна (розріджені градієнти, пам'ять), не над мітками.
- **W=label-features (ПОПЕРЕДНЬО)** — за індексною підказкою; індексні notes прямо кажуть: «W=label-features is an assumption from the Microsoft XC lineage, not from the abstract». Вторинне свідчення: оцінювання на LF-* колекціях (LF-AmazonTitles-131K / -1.3M, kharbanda2024gandalf Table 3, p. 6), де мітки мають текст, і конфігурація «NGAME + Renee» (NGAME — двоенкодер з ознаками міток). Альтернатива — none, якщо текст покаже, що OvA-ваги не ініціалізуються/не регуляризуються ознаками міток.
- **M=text** — LF-AmazonTitles (назви товарів → назви товарів) та стандартні XC-бенчмарки (index: abstract; kharbanda2024gandalf).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| LF-AmazonTitles-131K | ≈131K (за назвою) | — | результати «NGAME + Renee» у kharbanda2024gandalf, Table 3, p. 6 |
| LF-AmazonTitles-1.3M | ≈1.3M (за назвою) | — | результати «NGAME + Renee» у kharbanda2024gandalf, Table 3, p. 6 |
**max_L:** null — у власному тексті не перевірено; анотація говорить лише про «label sets potentially in hundreds of millions» (index: notes — це мотивація, не експеримент). Вторинно: конфігурація NGAME+Renee звітується на LF-AmazonTitles-1.3M (≈1.3M міток за назвою колекції; точне L — в картці kharbanda2024gandalf/T10).

## 5. Метрики та ключові числа (усі — вторинні або з анотації)
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1, NGAME + Renee (з Gandalf: 45.86) | 46.05 | LF-AmazonTitles-131K | kharbanda2024gandalf, Table 3, p. 6 |
| PSP@1, NGAME + Renee (з Gandalf: 40.49) | 38.47 | LF-AmazonTitles-131K | kharbanda2024gandalf, Table 3, p. 6 |
| P@1, NGAME + Renee (з Gandalf: 56.88) | 56.04 | LF-AmazonTitles-1.3M | kharbanda2024gandalf, Table 3, p. 6 |
| PSP@1, NGAME + Renee (з Gandalf: 26.56 — падіння) | 28.54 | LF-AmazonTitles-1.3M | kharbanda2024gandalf, Table 3, p. 6 |
| Прискорення навчання | «over an order of magnitude» | — | index: abstract |
| Точність | «state-of-the-art accuracy on standard XC benchmarks» | — | index: abstract |

## 6. Що бере огляд
- §5 (еволюція): 2023 — контраргумент до всієї деревно-гібридної лінії: розбиття міток було відповіддю на системні, а не статистичні обмеження; разом з MHE (liang2024mhe, факторизований вихід без кластеризації) формує пару «без дерева» проти PECOS/XR-Transformer/LightXML.
- §7.1 / §7.3 / T6: ⟨none, none, 0, label-features?, text⟩, hybrid=false {neural-encoder}; partition_pipeline=false; у T6 позначити W як попереднє.
- §7.8 / T7: вартість — повний OvA-шар L×d на GPU; «over an order of magnitude» швидше за наївне наскрізне навчання (abstract); обмеження — GPU-пам'ять (index: description_uk); чисел без тексту немає.
- §9 / T12: PSP@1 NGAME+Renee на LF-AmazonTitles-1.3M = 28.54 (kharbanda2024gandalf) — хвостова метрика доступна лише вторинно.
- §11 / T10: LF-AmazonTitles-131K / -1.3M (вторинно).
- §13: питання «коли розбиття міток справді потрібне» — Renee як емпіричний тест (index: description_uk).

## 7. Цитати ≤15 слів
- contrary to the modular-training consensus (парафраз, не дослівно — index: abstract (paraphrase, not verbatim)) (index: abstract — переказ, не дослівна цитата статті)

## 8. Розбіжності, застереження, зв'язки
- W — єдина невизначеність кодування; індексні notes самі позначають label-features як припущення. Лишаю label-features з прапорцем «провізорно»; кодувальний прохід має перевірити за текстом (ініціалізація OvA-ваг ознаками міток / бутстрап від NGAME).
- max_L: індекс null; «hundreds of millions» у анотації — потенціал, не експеримент. Не заповнюю.
- Бібліографія: DOI і arXiv відсутні (Crossref/arXiv негативні — index: notes); заголовок на сторінці MLSys у капслоку, нормалізовано (index: notes); сторінки 646–665 і дата 2023-03-18 — facts:r2-normative-metrics (confidence high).
- Числа Gandalf стосуються конфігурації «NGAME + Renee», а не Renee «з нуля»; не використовувати як самостійні результати Renee у T13 без первинної таблиці.
- Код: не перевірено → code_available=null.
- Зв'язки: dahiya2023ngame (енкодер-хост), dahiya2021siamesexml (модульний конвеєр, до якого Renee є контраргументом; SiameseXML-картка згадує Renee як спадкоємця «dual-encoder + ANN + OvA»), kharbanda2024gandalf (вторинні числа), liang2024mhe (інший «без дерева» підхід), babbar2017dismec (лінійний OvA-предок).
