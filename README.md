# Chatty CV test - solution

Решение тестового задания «инженер компьютерного зрения, робот Chatty» (CrazyBots):
образ контейнера `linux/arm64`, который отвечает на задачи через `/solution/run <task> /in <out> [--variant av|v]`.

**Образ для сдачи:** [solution.tar.gz (release v1)](https://github.com/zavaruev/chatty-cv-test/releases/download/v1/solution.tar.gz) -
загружается `docker load -i solution.tar.gz`, тег `chatty-cv-solution:latest`, архитектура linux/arm64.

## Результаты на `test`

| задача | метрика (главная) | значение | порог | цель | task points |
|---|---|---|---|---|---|
| asd, av | balanced accuracy | 0.670 | 0.82 | 0.90 | 0.00 |
| asd, v | balanced accuracy | 0.586 | 0.72 | 0.82 | 0.00 |
| age | balanced accuracy | 0.607 | 0.68 | 0.85 | 0.00 |
| mood | macro F1 | 0.596 | 0.65 | 0.80 | 0.00 |
| gestures | macro F1 | 0.937 | 0.90 | 0.97 | 6.74 |
| notebook | lines read exactly | 0.014 | 0.95 | 0.99 | 0.00 |

Полные выводы `tools/metrics.py` и разбор ошибок - в `reports/results_template.md`.

## Что внутри

```
solution/               программа, которая кладётся в образ как /solution
  run                   точка входа: <task> /in <out> [--variant av|v], код 3 для несданных задач
  chattylib/            общий код (ONNX-инференс, обработка ASD/тетради, камера)
  tasks/                по модулю на задачу
work/                   обучение и эксперименты (на GPU), не входит в образ
  train_*.py            обучение моделей
  asd_proc.py           извлечение каузальных ASD-признаков
  asd_parallel.py       параллельная пересборка клипов AVA
docker/                 сборка образа (x86 для проверки, arm64 для сдачи)
reports/                результаты и трассировка решения
```

## Как воспроизвести

```bash
# 1. данные и клипы AVA (из архива задания)
python tools/prepare_asd.py data/asd/dev   # или work/asd_parallel.py для параллельной сборки

# 2. обучение (на GPU-контейнере): см. work/run_gpu_trains.sh
# 3. ответы и метрики
sh work/make_answers.sh age
# 4. образ
docker build -f Dockerfile.amd64 -t chatty-cv-solution:latest .     # локальная проверка
docker build -f Dockerfile.arm64 -t chatty-cv-solution:latest .     # сдача (linux/arm64)
```

Полный прогон как у проверяющих: `python tools/check_submission.py solution.tar.gz`.

## Ограничения и честность

Все данные и веса перечислены в `reports/TRAINING.md`. Обучение шло только на открытых `dev`-частях;
`test` использовался исключительно для измерения. Никакой сети во время работы образа нет.

Лицензии использованных моделей и данных - в `reports/results_template.md`, раздел 3.
