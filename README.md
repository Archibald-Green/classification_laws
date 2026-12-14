# Классификация юридических текстов на русском и казахском

Ноутбук `classification_rule.ipynb` сравнивает девять методов на validation и на 100 диагностических вопросах. При `TRAIN_FROM_SCRATCH = False` (по умолчанию) он использует готовые модели на CPU. Метрики, матрицы ошибок и таблицы пересчитываются из предсказаний.

## Подготовка окружения

Установите Python 3.11 и выполните команды из корня проекта. Для Windows и Linux `requirements.txt` выбирает CPU-сборку PyTorch. Для Apple Silicon используется сборка PyTorch с PyPI.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

**Linux и macOS**

```shell
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

Откройте `classification_rule.ipynb`, выберите ядро этого окружения и выполните **Restart Kernel and Run All Cells**. Все модели, стоп-слова и ресурсы Stanza для казахского уже находятся в `models/`. После установки библиотек ноутбук работает без сети. В первом запуске он автоматически собирает разделённые файлы в `.cache/model_bundle/` и проверяет контрольные суммы. Последующие запуски используют готовый кэш.

В последней ячейке ответьте на два приглашения. Сначала введите `RU` или `KZ`, затем свой вопрос. Ноутбук выведет предсказания всех девяти моделей.

## Обучение с нуля

Установите `TRAIN_FROM_SCRATCH = True` в первой ячейке кода и выполните заново все ячейки. Ноутбук предобработает исходные тексты, обучит все девять методов с исходными гиперпараметрами и пересчитает оценки. Обучение FastText и TextCNN и предобработка казахских текстов могут занять значительное время. Новые веса и история TextCNN, предсказания и метрики сохраняются в отдельной подпапке `runs/legal_nlp_from_scratch/`.

## Файлы для репозитория

Добавьте в Git ноутбук, `model_bundle.py`, три CSV, `requirements.txt`, `README.md`, `.gitignore`, `.gitattributes` и всю папку `models/` вместе с файлами `.part01`, `.part02` и остальными частями. Крупнейший файл занимает 24 МиБ. Для загрузки достаточно обычного Git. [Ограничения GitHub на размер файлов](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

```text
project_classification/
├── classification_rule.ipynb
├── model_bundle.py
├── dataset.csv
├── splits.csv
├── legal_queries_ru_kz_100.csv
├── requirements.txt
├── README.md
├── .gitignore
├── .gitattributes
└── models/
    ├── manifest.json
    ├── THIRD_PARTY.md
    ├── processed_*.joblib
    ├── {bow,tfidf,word_ngram,char_ngram}_*.joblib
    ├── ft_classifiers_*.joblib
    ├── ft_*_v2.model.part*
    ├── ft_*_v2.model.wv.vectors_ngrams.npy.part*
    ├── {unigram,context}_*.pt
    ├── stanza/
    └── stopwords/
```

В `models/` **54 файла, 594 890 025 байт (567,3 МиБ)**, включая языковые ресурсы. Таблица показывает размеры логических файлов после сборки. Каждая часть, кроме последней, занимает 25 165 824 байта. Код языка `kk` в именах файлов соответствует `KZ` в ноутбуке.

| Файл в `models/` | Размер, байт | Содержимое |
| --- | ---: | --- |
| `manifest.json` | 5 091 | Контрольные суммы, размеры, число частей и порядок классов |
| `processed_train_ru.joblib` | 10 787 039 | ID, леммы и обработанные тексты RU train |
| `processed_val_ru.joblib` | 4 393 354 | ID, леммы и обработанные тексты RU validation |
| `processed_train_kk.joblib` | 8 215 792 | ID, леммы и обработанные тексты KZ train |
| `processed_val_kk.joblib` | 3 394 511 | ID, леммы и обработанные тексты KZ validation |
| `bow_ru.joblib` | 1 055 441 | BoW и два классификатора Naive Bayes для RU |
| `bow_kk.joblib` | 892 193 | BoW и два классификатора Naive Bayes для KZ |
| `tfidf_ru.joblib` | 406 615 | TF-IDF и SVM для RU |
| `tfidf_kk.joblib` | 329 607 | TF-IDF и SVM для KZ |
| `word_ngram_ru.joblib` | 2 994 215 | Словесные N-граммы и SVM для RU |
| `word_ngram_kk.joblib` | 2 687 111 | Словесные N-граммы и SVM для KZ |
| `char_ngram_ru.joblib` | 1 938 711 | Символьные N-граммы и SVM для RU |
| `char_ngram_kk.joblib` | 2 022 375 | Символьные N-граммы и SVM для KZ |
| `ft_classifiers_ru.joblib` | 10 685 | Logistic Regression и SVM на FastText для RU |
| `ft_classifiers_kk.joblib` | 10 685 | Logistic Regression и SVM на FastText для KZ |
| `ft_ru_v2.model` | 26 318 392 | FastText RU, 2 части |
| `ft_ru_v2.model.wv.vectors_ngrams.npy` | 120 000 128 | Подсловные векторы FastText RU, 5 частей |
| `ft_kk_v2.model` | 25 372 199 | FastText KZ, 2 части |
| `ft_kk_v2.model.wv.vectors_ngrams.npy` | 120 000 128 | Подсловные векторы FastText KZ, 5 частей |
| `unigram_ru.pt` | 203 003 | Веса и история TextCNN Unigram RU, 13 эпох |
| `unigram_kk.pt` | 203 259 | Веса и история TextCNN Unigram KZ, 19 эпох |
| `context_ru.pt` | 199 989 | Веса и история TextCNN Context RU, 11 эпох |
| `context_kk.pt` | 200 373 | Веса и история TextCNN Context KZ, 20 эпох |
| `stanza/resources.json` | 543 756 | Описание ресурсов Stanza |
| `stanza/kk/tokenize/ktb_nocharlm.pt` | 633 421 | Токенизация KZ |
| `stanza/kk/mwt/ktb.pt` | 552 883 | Раскрытие многословных токенов KZ |
| `stanza/kk/pos/ktb_charlm.pt` | 35 044 797 | Морфологическая разметка KZ, 2 части |
| `stanza/kk/lemma/ktb_nocharlm.pt` | 2 024 473 | Лемматизация KZ |
| `stanza/kk/forward_charlm/oscar.pt` | 19 637 786 | Прямая символьная языковая модель |
| `stanza/kk/backward_charlm/oscar.pt` | 19 637 787 | Обратная символьная языковая модель |
| `stanza/kk/pretrain/fasttext157.pt` | 185 166 299 | Словарь для морфологической разметки, 8 частей |
| `stopwords/russian` | 1 235 | Стоп-слова RU |
| `stopwords/kazakh` | 3 880 | Стоп-слова KZ |

Источники языковых ресурсов указаны в [models/THIRD_PARTY.md](models/THIRD_PARTY.md). Папки `checkpoints/`, `runs/`, `trash/` и `.cache/` относятся к локальным запускам и исключены из Git.

## Совместимость и результаты

- Предобработка и классические модели взяты из `checkpoints/legal_nlp_final_v1/41e5b314ff10ac01/`. Ноутбук сопоставляет обработанные тексты с текущим train и validation по ID. FastText взят из `checkpoints/textcnn_before_cuda/`. Пересчитанные признаки FastText для train и validation совпали с сохранёнными матрицами признаков.
- Веса четырёх TextCNN взяты из `checkpoints/textcnn/`. Их метрики validation воспроизводятся с выбранными FastText RU/KZ. С теми же FastText веса из `runs/legal_nlp_from_scratch/` дают другие метрики.
- История до лучшей эпохи включительно взята из чекпоинтов с исходной точностью. Последующие эпохи восстановлены из журнала `trash/pro.ipynb` с точностью до четырёх знаков. История используется для графиков обучения. Метрики validation, матрицы ошибок и диагностика рассчитываются из текущих предсказаний.
- При отсутствующем или несовместимом файле данных или моделей проверка в первой ячейке кода останавливает запуск. Предсказания и таблицы сохраняются в новую подпапку `runs/legal_nlp_saved_models/` или `runs/legal_nlp_from_scratch/` в зависимости от режима.
