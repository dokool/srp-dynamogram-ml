# SRP-Dyno-Classifier

![Static Badge](https://img.shields.io/badge/USPTU)
![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Docker](https://img.shields.io/badge/Docker-✓-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-009688.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30-FF4B4B.svg)

Проект представляет собой конвейер данных (Data Pipeline) для автоматизированной диагностики нефтедобывающих скважин, оборудованных штанговыми насосами (ГШН). Система предназначена для обработки данных и классификации режимов работы скважины с помощью моделей машинного обучения.

## Организация проекта

```
├── LICENSE                 <- Лицензия открытого ПО (например, MIT)
├── Makefile                <- Команды для автоматизации: `make setup`, `make train`, `make docker-up`
├── README.md               <- Главный README для разработчиков
├── docker-compose.yml      <- Оркестрация контейнеров: backend, frontend, nginx
├── .dockerignore           <- Файлы, исключаемые из Docker-образов
├── .gitignore              <- Файлы, исключаемые из репозитория
├── .env.example            <- Шаблон переменных окружения (секреты, конфиги)
│
├── data/                   <- Данные
│   ├── external/           <- Данные из сторонних источников
│   ├── interim/            <- Промежуточные данные после трансформации
│   ├── processed/          <- Готовые наборы данных для обучения моделей
│   └── raw/                <- Оригинальные, неизменяемые данные (.db, .px, .mb с вышек)
│
├── backend/                <- Backend API (FastAPI)
│   ├── requirements.txt    <- Зависимости бэкенда
│   ├── Dockerfile          <- Сборка образа бэкенда
│   └── app/
│       ├── __init__.py
│       └── main.py         <- Точка входа FastAPI, роуты (/predict, /health)
│
├── frontend/               <- Frontend интерфейс (Streamlit)
│   ├── requirements.txt    <- Зависимости фронтенда
│   ├── Dockerfile          <- Сборка образа фронтенда
│   └── app/
│       ├── __init__.py
│       ├── main.py         <- Точка входа Streamlit
│       └── components/     <- UI-компоненты (графики, таблицы, загрузчик файлов)
│
├── models/                 <- Сериализованные модели для продакшена
│   ├── production/         <- Актуальная версия модели для API
│   └── archive/            <- Архив старых версий моделей
│
├── notebooks/              <- Jupyter-ноутбуки для исследований
│   └── 1.0-<инициалы>-<описание>.ipynb  <- Например: 1.0-mva-exploratory-analysis
│
├── nginx/                  <- Веб-сервер (Reverse Proxy)
│   ├── Dockerfile          <- Сборка образа nginx
│   ├── nginx.conf          <- Конфигурация: SSL, rate limiting, проксирование
│   └── ssl/                <- SSL-сертификаты (Let's Encrypt)
│       └── .gitkeep
│
├── docs/                   <- Документация проекта (MkDocs)
│
├── references/             <- Справочные материалы
│
├── reports/                <- Отчеты и визуализации
│   └── figures/            <- Сгенерированные графики для диплома и статей
│
├── tests/                  <- Тесты
│   ├── __init__.py
│   ├── test_api.py         <- Тесты эндпоинтов FastAPI
│   ├── test_model.py       <- Тесты ML-модели
│   └── test_security.py    <- Тесты безопасности
│
├── pyproject.toml          <- Конфигурация проекта: метаданные
├── requirements.txt        <- ОБЩИЕ зависимости для локальной разработки
│
└── srp_dyno_classifier/    <- Исходный код основного пакета
    ├── __init__.py
    ├── config.py           <- Глобальные настройки и константы
    ├── dataset.py          <- Загрузчики и генераторы данных
    ├── features.py         <- Инженерия признаков
    ├── modeling/           <- Логика моделей
    │   ├── __init__.py
    │   ├── predict.py      <- Инференс модели
    │   └── train.py        <- Обучение модели
    └── plots.py            <- Функции визуализации
```

--------

