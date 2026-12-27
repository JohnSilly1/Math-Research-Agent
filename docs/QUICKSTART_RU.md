# Math Research Agent — быстрый старт

Этот документ показывает минимальный путь от одной математической задачи до проверяемого отчёта. Дополнительные слои включаются только явно.

## 1. Установка

```bash
python -m pip install -e ".[dev]"
```

## 2. Запуск одной задачи

```bash
math-research-agent \
  "Prove that n^3 - n is divisible by 6 for every integer n."
```

По умолчанию работают только детерминированные анализ, инструменты, verifier и critic. LLM, swarm, память, cascade, audit и Lean выключены.

Для вывода структурированных временных метрик:

```bash
math-research-agent \
  "Prove that n^3 - n is divisible by 6 for every integer n." \
  --profile \
  --metrics-json run_metrics.json
```

В `stage_timings_ms` отдельно видны анализ, retrieval, генерация гипотез, verification loop и записи памяти.

## 3. End-to-end smoke suite

Десять задач покрывают истинные и ложные делимости, универсальную простоту, квадратные уравнения и базовые неравенства.

```bash
math-research-smoke --profile default --repeat 3 --sla-ms 1000
```

Полный локальный профиль без LLM:

```bash
math-research-smoke --profile full-local --repeat 3 --sla-ms 1000
```

Он включает bounded swarm, positive/negative memory, verification cascade и audit с буфером.

## 4. Реальный Lean 4

`LeanCLIProofChecker` запускает настоящий Lean-процесс. Lean и Mathlib не входят в Python-пакет и должны быть установлены отдельно.

Проверить доступность окружения из Python:

```python
from math_research_agent.formal import LeanCLIProofChecker

checker = LeanCLIProofChecker(
    ("lake", "env", "lean"),
    project_dir="/path/to/mathlib-project",
)
print(checker.probe())
```

### Проверка готового proof term

Файл `proof.term` должен содержать только tactic term, например `by positivity`.

```bash
math-research-agent \
  "Prove that x^2 >= 0." \
  --formal-proof-term-file proof.term \
  --lean-command "lake env lean" \
  --lean-project-dir /path/to/mathlib-project
```

Статус `FORMAL` появляется только при `returncode == 0` от Lean на собранном theorem source.

### Локальный prover как subprocess

```bash
math-research-agent \
  "Prove that x^2 >= 0." \
  --formal-prover-command "python local_prover_adapter.py" \
  --lean-command "lake env lean" \
  --lean-project-dir /path/to/mathlib-project
```

Команда получает JSON на stdin и возвращает:

```json
{"proof_term": "by positivity"}
```

Адаптер не решает статус истинности. Его вывод всегда повторно проверяется Lean.

## 5. Память стратегий

По умолчанию используется фиксированный dependency-free `MathNormalizedHashEmbedder`. Он не обучается и не перестраивает индекс при `add()`.

Для sentence-transformers:

```bash
python -m pip install -e ".[memory]"
export MRA_MEMORY_EMBEDDING_BACKEND=sentence-transformer
export MRA_MEMORY_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Запись поддерживает batch embeddings и одну SQLite-транзакцию через `remember_many()`/`remember_failures()`.

Локальный memory benchmark:

```bash
python scripts/benchmark_memory.py \
  --count 10000 \
  --batch-size 500 \
  --candidate-limit 500 \
  --json memory_benchmark.json
```

Поиск остаётся candidate-limited exact cosine после SQL-фильтрации. Это осознанный предел текущей версии, а не ANN/HNSW.

## 6. Swarm

Текущий swarm параллельно **генерирует гипотезы** через bounded `ThreadPoolExecutor`. Он не выполняет инструменты внутри каждого агента и не является распределённым proof-search кластером.

В отчёте доступны:

- `wall_time_ms`;
- `max_concurrent_observed`;
- длительность и статус каждого sub-agent;
- число кандидатов до и после дедупликации.

Истинность по-прежнему определяется общим deterministic verification cascade.

## 7. Добавление инструмента

Реализуйте typed handler и зарегистрируйте его в `ToolRegistry`:

```python
from math_research_agent.math_tools.tool_registry import ToolRegistry, ToolSpec

registry = ToolRegistry()
registry.register(
    ToolSpec(
        request_name="my_tool",
        tool_name="my_tool_v1",
        handler=my_handler,
    )
)
```

Handler должен возвращать `ExperimentResult`. Исключения и timeout проходят через `run_tool_safely` и становятся structured `ERROR`.

## 8. Audit log

```python
from math_research_agent.audit.hash_chain import HashChainAuditLogger

logger = HashChainAuditLogger(
    "audit.jsonl",
    buffer_size=64,
    fsync=False,
)
```

- `buffer_size=1` сохраняет прежнюю запись каждого события сразу;
- больший буфер снижает число disk writes;
- `flush()` вызывается агентом в конце run;
- `verify()` проверяет sequence, previous hash и SHA-256/HMAC всей логической цепочки.

HMAC нужен только при наличии внешней модели угроз. Без ключа используется SHA-256 tamper evidence.

## 9. Тесты

```bash
python -m pytest -q
python scripts/test_inventory.py
```

Категории:

- `unit` — изолированные компоненты;
- `integration` — несколько слоёв вместе;
- `e2e` — полный локальный workflow;
- `external` — реальный Lean/Mathlib, автоматически skipped без окружения.

Запуск external Lean tests выполняется явно:

```bash
MRA_RUN_EXTERNAL_LEAN_TESTS=1 \
MRA_LEAN_COMMAND="lake env lean" \
MRA_LEAN_PROJECT_DIR=/path/to/mathlib-project \
python -m pytest -q -m external
```


## 10. DeepSeek-compatible LLM и benchmark

Установите optional dependency и задайте точный model id из своего endpoint:

```bash
python -m pip install -e ".[deepseek,dev]"
export DEEPSEEK_API_KEY='...'
export DEEPSEEK_MODEL='точный-model-id'
```

Одна задача:

```bash
math-research-agent \
  "Prove that n^3 - n is divisible by 6 for every integer n." \
  --llm-provider deepseek \
  --deepseek-model "$DEEPSEEK_MODEL" \
  --profile
```

Формальный кандидат с обязательным Lean gatekeeper:

```bash
math-research-agent \
  "Prove that x^2 >= 0." \
  --llm-provider deepseek \
  --deepseek-model "$DEEPSEEK_MODEL" \
  --llm-formal \
  --lean-command "lake env lean" \
  --lean-project-dir /path/to/mathlib-project
```

CLI сначала проверяет Lean и не делает платный formal-вызов, если checker недоступен. Полный
benchmark workflow, raw baseline, request cap и расчёт цены описаны в
[`DEEPSEEK_BENCHMARK_RU.md`](DEEPSEEK_BENCHMARK_RU.md).
