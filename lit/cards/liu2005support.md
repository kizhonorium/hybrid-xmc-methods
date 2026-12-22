# liu2005support — Support Vector Machines Classification with a Very Large-Scale Taxonomy (ієрархічні SVM на повній таксономії Yahoo! Directory)

**Бібл.:** Liu T.-Y., Yang Y., Wan H., Zeng H.-J., Chen Z., Ma W.-Y. Support vector machines classification with a very large-scale taxonomy. ACM SIGKDD Explorations Newsletter, 7(1), pp. 36–43, 2005. DOI: 10.1145/1089815.1089821 · статус: verified (Crossref).
**Повний текст:** недоступний (ACM 403; `lit/text/liu2005support.txt` відсутній; фактів у `lit/facts/` немає). Картка — з анотації індексу та з характеристик у ПОВНИХ текстах gopal2013recursive (як [22]) і mao2019hilap (як TD-SVM). Числа — лише вторинні, з адресами у тих текстах.

## 1. Проблема, яку розв'язує
Перша оцінка SVM на ПОВНІЙ таксономії Yahoo! Directory — «hundreds of thousands of categories, deep hierarchy, skewed distribution» (index.json: abstract). Питання: чи масштабуються плоскі та ієрархічні SVM за часом, і якої якості вони досягають; додатково — аналіз стратегій налаштування порогів за часом і точністю (index.json: abstract). Розрідженість даних, задокументована цією статтею і перецитована пізніше: «76% of the class-labels in the Yahoo! Directory have less than 5 positive instances» (gopal2013recursive, §1, p. 1, з посиланням на [22]).

## 2. Метод (за вторинними джерелами)
Top-down («pachinko-machine») ієрархічні SVM: «the classification task is decomposed into sub-tasks recursively, and each node of the hierarchy has an independently trained classifier. The hierarchy is only used to partition the training data and not used any further in the training» (gopal2013recursive, §1, p. 1, про [11],[36],[22],[18]). У Mao 2019: «Many previous studies (Liu et al., 2005; Sun and Lim, 2001) train a set of local classifiers and make predictions in a top-down manner» (mao2019hilap, §5, p. 9). Порівняно з плоскими SVM ієрархічні «are shown to be efficient enough at this scale, but effectiveness remains far from satisfactory» (index.json: abstract). Гібридизації немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | given-taxonomy | 2 | none | text | inferred (анотація + вторинні тексти) |
- **P=disjoint** — простір категорій розбито самою таксономією: класифікатор кожного вузла бачить лише піддерево (gopal2013recursive §1, p. 1 — «partition the training data»); мітка належить рівно одному батькові у дереві (перехресні посилання Yahoo!, якщо були, — неперевірено).
- **G=given-taxonomy** — таксономія Yahoo! Directory (index.json: abstract).
- **R=2** — жорстке top-down обмеження: рішення факторизується по дереву, класифікатори вузлів навчаються незалежно на локальних даних («pachinko-machine», gopal2013recursive §1, p. 1); рубрика відносить top-down до R=2. Ніякого структурного доданка втрат (R=3) чи індексу над навченою структурою (R=1).
- **W=none** — стратегії порогів (index.json: abstract) стосуються калібрування рішень при перекошеному розподілі, не перезважування навчання.
- **M=text** — веб-сторінки Yahoo! Directory (index.json: abstract).

## 4. Датасети й масштаб
| Колекція | L | N | Глибина | Частка рідкісних | Джерело |
|---|---|---|---|---|---|
| Yahoo! Directory (повна таксономія) | «hundreds of thousands of categories» (точне число не надруковано в доступних джерелах) | null | «deep hierarchy» | 76 % класів мають < 5 позитивних прикладів | index.json: abstract; gopal2013recursive §1, p. 1 (цитує [22]) |
**max_L:** null. Орієнтир «~132 K категорій», названий у завданні пакета, НЕ підтверджений жодним доступним джерелом (індекс: «Exact category count not seen in the abstract»; фактів немає) — потребує перевірки за первинним PDF; у T10/T13 позначити як «неперевірено».

## 5. Метрики та ключові числа (лише вторинні)
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Частка класів з < 5 позитивних прикладів | 76 % | Yahoo! Directory | gopal2013recursive, §1, p. 1 (цитує [22]) |
| TD-SVM (метод Liu et al. 2005) Micro / Macro-F1 / EBF | 80.1 / 50.7 / 80.5 (HiLAP 83.3 / 60.1 / 85.0) | RCV1 (103) | mao2019hilap, Table 2, p. 6 |
| TD-SVM Micro / Macro-F1 / EBF | 73.7 / 43.7 / 75.0 | NYT (115) | mao2019hilap, Table 3, p. 6 |
| TD-SVM Micro / Macro-F1 / EBF | 67.2 / 40.5 / 67.8 | Yelp (539) | mao2019hilap, Table 3, p. 6 |
| TD (top-down pachinko SVM, [22] серед джерел) Macro-F1 | 20.01 (HR-SVM 28.94) / 22.30 (33.12) / 21.07 (25.69) | LSHTC-small / DMOZ-2010 / DMOZ-2011 | gopal2013recursive, Table 3, p. 8 |
| TD час навчання (найшвидший серед усіх) | 0.11 / 3.97 / 16.39 / 21.34 хв | LSHTC-small / DMOZ-2010 / DMOZ-2011 / SWIKI-2011 | gopal2013recursive, Table 4, p. 9 |

## 6. Що бере огляд
- §5 (еволюція) / §8.1: історична фіксація стелі класичного top-down HTC — масштабується за часом на 10^5 категорій, але «far from satisfactory» за якістю; звідси мотивація XMC-традиції (індекси/дерева над навченими структурами) і R=3-регуляризаторів (Gopal & Yang 2013 прямо відштовхуються від [22]).
- §3.3 / §9 (хвіст): найраніше кількісне свідчення довгого хвоста у веб-таксономії — 76 % класів < 5 прикладів (через Gopal 2013).
- §8.2 (межа масштабу) / T10: Yahoo! Directory як колекція — L «сотні тисяч», глибока, перекошена; точні L/N/глибина — неперевірено.
- T6: ⟨disjoint, given-taxonomy, 2, none, text⟩; partition_pipeline=true (таксономія як конвеєр top-down); hybrid=false.
- T12: стратегії порогів (index.json: abstract) — ранній приклад аналізу «метрика × припущення» для перекошених розподілів.
- T13: звірити «~132 K» з первинним PDF; Gopal 2013 (§1, p. 1) дає для ODP 766 930 класів — інша таксономія, не плутати.

## 7. Цитати ≤15 слів (усі — з вторинних джерел)
- «76% of the class-labels in the Yahoo! Directory have less than 5 positive instances» (gopal2013recursive, §1, p. 1, цитує [22])
- «The hierarchy is only used to partition the training data» (gopal2013recursive, §1, p. 1, про pachinko-моделі, зокрема [22])
- «train a set of local classifiers and make predictions in a top-down manner» (mao2019hilap, §5, p. 9, про Liu et al. 2005)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨disjoint, given-taxonomy, 2, none, text⟩ прийнята; coding_source=inferred.
- multilabel — невідомо (Yahoo! Directory допускає кілька категорій на сайт; у доступних джерелах не сказано) → null у сайдкарі.
- «~132 K категорій» — не з джерел; лишаю max_L=null і прапорець для перевірки.
- Числа TD-SVM у Mao 2019 і TD у Gopal 2013 — реалізації методу Liu et al. 2005 іншими авторами на інших колекціях; не є результатами самої статті.
- Зв'язки: gopal2013recursive (мотивація й базова лінія TD), mao2019hilap (TD-SVM), xue2008deep (наступний крок для веб-таксономій: звужувати пошуком).
