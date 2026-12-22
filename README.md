# Chatty CV test - solution

Решение тестового задания «инженер компьютерного зрения, робот Chatty» (CrazyBots):
образ контейнера `linux/arm64`, который отвечает на задачи через `/solution/run <task> /in <out> [--variant av|v]`.

**Образ для сдачи:** [solution.tar.gz (release 0.0.1)](https://github.com/zavaruev/chatty-cv-test/releases/download/0.0.1/solution.tar.gz) -
загружается `docker load -i solution.tar.gz`, тег `chatty-cv-solution:latest`, архитектура linux/arm64, ~218 МБ.

## Результаты на `test`

| задача | метрика (главная) | значение | порог | цель | task points |
|---|---|---|---|---|---|
| asd, av | balanced accuracy | 0.670 | 0.82 | 0.90 | 0.00 |
| asd, v | balanced accuracy | 0.586 | 0.72 | 0.82 | 0.00 |
| age | balanced accuracy | 0.637 | 0.68 | 0.85 | 0.00 |
| mood | macro F1 | 0.656 | 0.65 | 0.80 | 1.54 |
| gestures | macro F1 | 0.937 | 0.90 | 0.97 | 6.74 |
| notebook | lines read exactly | 0.014 | 0.95 | 0.99 | 0.00 |
| pose | AP | 0.463 | 0.50 | 0.62 | 0.00 |
| teach | known accuracy | 0.081 | 0.45 | 0.80 | 0.00 |
| lips | WER | 0.814 | 0.35 | 0.15 | 0.00 |

Полные выводы `tools/metrics.py` и разбор ошибок - в `reports/results_template.md`.

## Что внутри

```
solution/               программа, которая кладётся в образ как /solution
  run                   точка входа: <task> /in <out> [--variant av|v], код 3 для несданных задач
  chattylib/            общий код: ONNX-инференс (nn.py), ASD (asd_proc.py), тетрадь (notebook_proc.py)
  tasks/                по модулю на задачу (asd, age, mood, gestures, notebook)
work/                   обучение и эксперименты (GPU), в образ не входит
  train_*.py            обучение моделей
  asd_parallel.py       параллельная пересборка клипов AVA
  make_answers.sh       прогон решения на test + официальные метрики
reports/                результаты (results_template.md) и список данных/весов (TRAINING.md)
submission/             ответы на test; solution.tar.gz - в GitHub Release
Dockerfile.amd64        локальная проверка на x86
Dockerfile.arm64        сборка для сдачи (linux/arm64)
```

## Как воспроизвести

```bash
# 1. клипы AVA из архива задания
python tools/prepare_asd.py data/asd/dev        # или work/asd_parallel.py - в 10 раз быстрее

# 2. обучение (на GPU): см. work/run_gpu_trains.sh
# 3. ответы и метрики по задаче
sh work/make_answers.sh age
# 4. образ
docker build -f Dockerfile.amd64 -t chatty-cv-solution:latest .   # локальная проверка
docker build -f Dockerfile.arm64 -t chatty-cv-solution:latest .   # сдача (linux/arm64)
docker save chatty-cv-solution:latest | gzip > solution.tar.gz
```

Полный прогон как у проверяющих: `python tools/check_submission.py solution.tar.gz`.

## Ограничения и честность

Все данные и веса перечислены в `reports/TRAINING.md`. Обучение шло только на открытых `dev`-частях;
`test` использовался исключительно для измерения. Никакой сети во время работы образа нет.

Лицензии использованных моделей и данных - в `reports/results_template.md`, раздел 3.

## Лицензия

Код и материалы репозитория распространяются по [GNU AGPL-3.0](LICENSE.md): используйте, меняйте и
распространяйте свободно; если вы предоставляете производный сервис по сети, вы обязаны открыть исходники
на тех же условиях. Для тех, кому это не подходит (в том числе для коммерческого использования закрытым
кодом), доступна **коммерческая лицензия** - свяжитесь с владельцем репозитория.

Сторонние компоненты (веса моделей, наборы данных) остаются под своими лицензиями - полный список
в `reports/results_template.md`, раздел 3, и `reports/TRAINING.md`.
