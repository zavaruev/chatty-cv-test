# Changelog

## 0.0.1 — 2026-12-22

Первый релиз решения тестового задания Chatty CV.

**Сдано**
- Образ контейнера `linux/arm64` (`solution.tar.gz`, `/solution/run`), все модели внутри, без сети.
- Обязательные задачи: `asd` (варианты `av` и `v`, каузальные), `age`, `mood`.
- Все пять модулей: `gestures`, `pose`, `notebook`, `teach`, `lips`.

**Метрики на `test`** (главная метрика задачи / task points)
| задача | значение | task points |
|---|---|---|
| asd av | BA 0.670 | 0.00 |
| asd v | BA 0.586 | 0.00 |
| age | BA 0.637 | 0.00 |
| mood | macro F1 0.656 | 1.54 |
| gestures | macro F1 0.937 | 6.74 |
| pose | AP 0.463 | 0.00 |
| notebook | lines exact 0.014 | 0.00 |
| teach | known acc 0.081 | 0.00 |
| lips | WER 0.814 | 0.00 |

**Проверки**
- Причинность ASD: официальная логика склейки (`asd_input` / `compare_causal`) — 100% совпадение решений, оба варианта.
- `tools/check_submission.py` на x86-эквиваленте образа (мини-копия age): формат, запуск, метрики.
- 55 автотестов, покрытие кода решения 96% (`pytest --cov`).
- CI GitHub Actions: unit-тесты + сборка `linux/arm64` образа под QEMU и smoke-тесты.

**Лицензия**
- AGPL-3.0 с возможностью коммерческой лицензии; сторонние веса и данные — под своими лицензиями
  (`reports/TRAINING.md`, `reports/results_template.md`).
