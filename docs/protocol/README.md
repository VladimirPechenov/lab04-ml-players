# Протокол выполнения лабораторной работы № 4

**Сегментация игроков и прогноз ухода**

Дисциплина «Игровой искусственный интеллект» · Печенов В. В., ИВТ‑465

В работе выполнены две задачи: по журналу сессий выделены стили игры и построена модель, которая оценивает риск отсутствия игрока в следующие 10 дней. Для проверки использованы **1 500 синтетических игроков**, **24 980 сессий** и фиксированный `seed=42`.

**Результат.** Рассчитано **16 признаков на игрока**, выделено **три сегмента**. Выбранная по валидации логистическая регрессия показала **ROC-AUC 0,9127** на тесте при требовании **не ниже 0,70**. Среди 60 игроков с наибольшим риском 59 действительно ушли.

[Выполненный ноутбук](../../notebooks/lab04.ipynb) · [График сегментов](../../results/clusters_pca.png) · [ROC-кривые](../../results/roc.png) · [Важность признаков](../../results/feature_importance.png)

## 1. Подготовка данных

Создан синтетический журнал, в котором одна строка соответствует одной сессии. Архетип задаёт типичные показатели боя, исследования и общения. Скрытая вовлечённость влияет на частоту и длительность сессий и на вероятность возврата. В журнале сохраняются события и контрольные поля `archetype` и `churned`. Вовлечённость остаётся внутренней переменной генератора. [Генератор `make()` · make_dataset.py, строки 9–58][generator]

| Что формируется | По каким дням | Правило |
|---|---|---|
| История для признаков `X` | **0–20 включительно** | Учитываются только сессии, известные на момент прогноза. Фильтр стоит перед группировкой по игроку. |
| Метка ухода `y` | **21–30 включительно** | `1` — визитов нет, `0` — есть хотя бы один визит. Метка вычисляется заново из событий. |

[Фильтрация истории · features.py, строки 6–16][window] · [Расчёт метки · features.py, строки 54–61][labels] · [Журнал сессий](../../data/events.csv)

## 2. Расчёт признаков

Сессии сгруппированы по `player_id`. Получена матрица **1 500 × 16**. Идентификатор служит индексом строки. В модель ухода передаются только числовые агрегаты из наблюдаемого окна.

| Признаки | Расчёт | Строки кода |
|---|---|---|
| 11 базовых | Число уникальных сессий, средняя и суммарная длительность, средние убийства и смерти, K/D, средняя доля исследования и число сообщений, активные дни, последний день, сессии на активный день. K/D сглажено по формуле `(Σ kills + 1) / (Σ deaths + 1)`. Частота в активный день равна `n_sessions / active_days`. | [features.py:17–32][base] |
| `len_std` | Выборочное стандартное отклонение длительности. Для одной сессии используется 0. | [features.py:33–34][len-std] |
| `night_share` | Доля сессий, начавшихся с 00:00 до 05:59. Рассчитана как среднее условия `hour < 6`. | [features.py:35–36][night] |
| `length_trend` | Наклон зависимости длительности от дня в секундах за день. Формула `Σ[(day − mean_day) × (length − mean_length)] / Σ[(day − mean_day)²]`. Для сессий, прошедших в один день, используется 0. | [features.py:37–43][length] |
| `activity_trend` | Относительное изменение частоты сессий. Формула `(late/10 − early/11) / ((early+late)/21)`, где `early` — сессии дней 0–10, `late` — сессии дней 11–20. Положительное значение означает рост частоты. | [features.py:44–48][activity] |
| `recency` | Число дней с последней сессии к моменту прогноза. Формула `20 − last_day`. | [features.py:49–50][recency] |

**Пример на игроке `p0000`.** Восемь сессий пришлись на семь активных дней — 3, 8, 11, 13, 16, 17 и 19. Две сессии состоялись на 16-й день. Поэтому `sessions_per_active_day = 8/7`, а `recency = 20 − 19 = 1`. В дни 21–30 сессий не было, поэтому целевая метка равна 1. [Строка признаков][example-x] · [Метка][example-y]

## 3. Сегментация игроков

Кластеризация выполнена по пяти признакам стиля — убийствам и смертям за сессию, K/D, исследованной доле и сообщениям за сессию. Перед расчётом расстояний признаки стандартизованы по формуле `(x − среднее) / стандартное отклонение`. Для каждого `k` от 2 до 7 запущен KMeans с 20 начальными инициализациями. [Подбор числа кластеров · models.py, строки 15–31][kmeans]

**Silhouette** для игрока рассчитывается как `(b − a) / max(a, b)`, где `a` — среднее расстояние до точек своего кластера, а `b` — наименьшее среднее расстояние до точек другого кластера. Чем ближе свой кластер и дальше ближайший соседний, тем выше оценка. Максимум среднего silhouette составил **0,6910 при k=3**. [График подбора k](../../results/silhouette.png)

| Кластер | Игроков | Отличительная характеристика |
|---|---:|---|
| 0 · Социальные | 523 | 10,96 сообщения за сессию в среднем |
| 1 · Бойцы | 493 | 9,01 убийства за сессию в среднем |
| 2 · Исследователи | 484 | 0,85 средняя исследованная доля |

Названия присвоены по средним значениям признаков. После кластеризации выполнена сверка с архетипами генератора. **ARI = 1,0000** означает, что разбиения совпали с точностью до номеров кластеров. Для графика применён PCA, две компоненты которого сохраняют **90,45% дисперсии** стандартизованных признаков. KMeans обучен в пространстве пяти признаков. [Профили и ARI · experiment.py, строки 37–56][profiles] · [Построение PCA · experiment.py, строки 72–86][pca] · [Профили кластеров][profile-csv]

## 4. Прогноз ухода

По игрокам выполнено стратифицированное разбиение — **900 train, 300 validation, 300 test**. На train обучены Dummy, логистическая регрессия и случайный лес из 300 деревьев. Для логистической регрессии `StandardScaler` и модель объединены в `Pipeline`, поэтому средние и масштабы рассчитаны только на train. Логистическая регрессия выбрана по validation ROC-AUC при сравнении со случайным лесом. После выбора рассчитаны тестовые метрики. [Разбиение и обучение · models.py, строки 42–56][split] · [Выбор и оценка · models.py, строки 57–70][selection]

| Модель | ROC-AUC validation | ROC-AUC test | Precision@top-20% |
|---|---:|---:|---:|
| Dummy (`prior`) | 0,5000 | 0,5000 | 0,4167 |
| **LogisticRegression** | **0,8690** | **0,9127** | **0,9833** |
| RandomForest | 0,8640 | 0,9121 | 0,9500 |

- **ROC-AUC** оценивает ранжирование по риску. Для пары «ушедший и вернувшийся» засчитывается 1, если риск ушедшего выше, 0,5 при равенстве и 0 в обратном случае. Dummy выдаёт всем одинаковый риск, поэтому AUC равен 0,5. [ROC-кривые](../../results/roc.png)
- **Precision@top-20%** — доля ушедших среди 20% игроков с самым высоким риском. В тесте выбрано 60 человек из 300, фактически ушли 59. Получено `59/60 = 0,9833`. [Расчёт · models.py, строки 34–39][precision] · [Тестовые прогнозы](../../results/test_predictions.csv)
- **95% bootstrap-интервал AUC — [0,882; 0,940].** Для фиксированной логистической регрессии выполнено 500 перевыборок тестовых игроков с возвращением. Границами служат квантили 2,5% и 97,5%. [Перевыборка · models.py, строки 71–79][bootstrap] · [Результаты в JSON][metrics]

## 5. Проверка утечки и интерпретация модели

**Контроль утечки.** Для тех же тестовых игроков отдельно проверена модель с одним признаком `last_day`, вычисленным по дням 0–30. Получено **ROC-AUC 1,0000**. Значение `last_day > 20` означает, что игрок уже посетил игру в периоде проверки. Поэтому такой признак раскрывает ответ. Для основного результата `last_day` вычислен по сессиям дней 0–20. [Проверка утечки · experiment.py, строки 57–63][leak] · [Тест временной границы][boundary-test]

**Важность признаков.** На тесте по одному перемешивались столбцы, после чего заново считался ROC-AUC уже обученной модели. Для каждого признака выполнено 15 перестановок. Наибольшее среднее падение ROC-AUC, **0,3034**, получено при перемешивании `avg_len`, средней длительности сессии. Это показывает зависимость прогноза от признака. Синтетическая вовлечённость одновременно влияет на длительность и возврат, поэтому причинный эффект длительности требует отдельной проверки. [Расчёт · models.py, строки 80–85][importance] · [График](../../results/feature_importance.png) · [Таблица важности][importance-csv]

## Воспроизведение

Главная функция `run()` связывает генерацию, признаки и модели, а затем сохраняет таблицы и графики в `results/`. На Windows `RUN.cmd` подготавливает окружение, пересчитывает эксперимент и открывает выполненный ноутбук. Команда `python -m lab04.experiment` пересчитывает результаты в уже настроенном окружении. [Точка входа · experiment.py, строки 25–39][run] · [Инструкция запуска](../../README.md#запуск-и-воспроизведение)

В тестах проверяются граница времени, расчёт метки, обработка одной сессии, независимость выборок, порог ROC-AUC и отбор игроков с наибольшим риском. [Тесты · test_pipeline.py, строки 9–49][tests] · [Проверки в CI](../../.github/workflows/ci.yml)

[generator]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/make_dataset.py#L9-L58
[window]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/features.py#L6-L16
[labels]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/features.py#L54-L61
[base]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/features.py#L17-L32
[len-std]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/features.py#L33-L34
[night]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/features.py#L35-L36
[length]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/features.py#L37-L43
[activity]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/features.py#L44-L48
[recency]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/features.py#L49-L50
[example-x]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/results/features.csv?plain=1#L1-L2
[example-y]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/results/labels.csv?plain=1#L1-L2
[kmeans]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/models.py#L15-L31
[profiles]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/experiment.py#L37-L56
[pca]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/experiment.py#L72-L86
[profile-csv]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/results/cluster_profiles.csv?plain=1#L1-L4
[split]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/models.py#L42-L56
[selection]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/models.py#L57-L70
[precision]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/models.py#L34-L39
[bootstrap]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/models.py#L71-L79
[metrics]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/results/metrics.json#L46-L71
[leak]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/experiment.py#L57-L63
[boundary-test]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/tests/test_pipeline.py#L9-L18
[importance]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/models.py#L80-L85
[importance-csv]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/results/feature_importance.csv?plain=1#L14-L17
[run]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/src/lab04/experiment.py#L25-L39
[tests]: https://github.com/VladimirPechenov/lab04-ml-players/blob/4cd2e045d047cafb8b7fc6443d253c13f4c091f8/tests/test_pipeline.py#L9-L49
