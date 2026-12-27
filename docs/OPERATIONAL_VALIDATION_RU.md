# Операционная проверка v0.5.0

## Что подтвердилось измерением

На среде сборки `Python 3.13.5`, `Linux x86_64`:

- default deterministic suite: median `3.661 ms`, p95 `18.325 ms`, max `56.901 ms`;
- полный локальный профиль без LLM: median `22.110 ms`, p95 `72.868 ms`,
  max `84.169 ms`;
- десять smoke-задач проходят ожидаемые verdict/verification-level проверки;
- LLM calls в deterministic smoke suite равны нулю.

Точные результаты сборки находятся в:

- `benchmarks/results/smoke_default_v0.5.0.json`;
- `benchmarks/results/smoke_default_v0.5.0.md`;
- `benchmarks/results/smoke_full_local_v0.5.0.json`;
- `benchmarks/results/smoke_full_local_v0.5.0.md`.

Эти числа не являются универсальным performance claim: они зависят от CPU, Python, размеров SQLite и подключённых внешних моделей.

## Разбор пяти рисков

### Over-engineering

Риск снижен feature flags и сохранением default linear path. Добавлены stage-level latency, event count, tool-call count и smoke SLA. Дополнительные слои не включаются автоматически.

### FORMAL как заглушка

Реальный `LeanCLIProofChecker` уже существовал, но был неудобен для end-to-end запуска. Теперь добавлены:

- environment probe;
- CLI-подключение Lean;
- replay готового proof term;
- vendor-neutral subprocess prover;
- external tests с реальным Lean/Mathlib.

Без установленного Lean external tests честно skipped. Пакет не заявляет реальный FORMAL результат в среде сборки.

### Память

Текущая память не использует TF-IDF/SVD. Она хранит fixed embeddings и делает SQL prefilter + exact cosine по ограниченному candidate set. Добавлены batch embeddings и batch SQLite transactions.

Локальный benchmark на 10 000 записей, batch `500`, embeddings `384`, candidate limit `500`
и доступном NumPy fast path показал примерно `2.8K records/s` при вставке и median search
около `64 ms`. Результат сохранён в `benchmarks/results/memory_10k_v0.5.0.json`.

Оставшийся предел: нет ANN backend. Для 100K+ записей нужен отдельный HNSW/sqlite-vec/FAISS adapter через существующий protocol.

### Swarm

Реализация действительно параллельная, но scope ограничен генерацией гипотез. Добавлена наблюдаемость фактической concurrency. Shared cancellation экспериментов не добавлялась, потому что инструменты выполняются после merge кандидатов в общем cascade.

### Audit

SHA-256 вычисления не являются заметным bottleneck на текущем масштабе; потенциальный bottleneck — число disk writes. Добавлен настраиваемый буфер и optional `fsync`. HMAC остаётся opt-in.

## Тестовая таксономия

`python scripts/test_inventory.py` печатает фактическое число collected test cases по категориям. External Lean tests считаются отдельно и skipped, если окружение отсутствует.

Для этой сборки:

- unit: `36`;
- integration: `61`;
- local e2e: `1`;
- external Lean: `2`;
- итог локальной среды: `98 passed, 2 skipped`.
