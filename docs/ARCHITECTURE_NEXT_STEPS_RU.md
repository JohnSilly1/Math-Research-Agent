# Math Research Agent: архитектура следующих пяти шагов

Документ описывает уже реализованный слой поверх исходного MVP. Базовый режим остаётся
детерминированным и линейным; LLM, formal proving, итерации и audit-chain включаются только
явной конфигурацией и/или dependency injection.

## Неподвижные инварианты

1. LLM создаёт только предложения (`ProblemSpec`, `Strategy`, `Hypothesis`), но не выставляет
   verdict и verification level.
2. `SAMPLED_TESTS` не повышается до универсального доказательства.
3. `SYMBOLIC` не называется `FORMAL`.
4. Контрпример проходит прежний отдельный `validate_counterexample` gatekeeper.
5. Любое исключение или timeout инструмента превращается `run_tool_safely` в
   `ExperimentStatus.ERROR` с `VerificationLevel.UNCHECKED`.
6. Все крупные переходы остаются в `TaskState.event_log`; при подключённом audit logger они
   также попадают в криптографическую append-only цепочку.

---

## 1. FORMAL backend как pluggable adapter

### Контракты

```python
class FormalProver(Protocol):
    name: str

    def propose_proof(
        self,
        claim: ParsedClaim,
        translation: LeanTranslation,
        *,
        timeout_seconds: float,
    ) -> FormalProofCandidate: ...


class LeanProofChecker(Protocol):
    name: str

    def check(
        self,
        source: str,
        *,
        timeout_seconds: float,
    ) -> LeanCheckResult: ...
```

`FormalProver` намеренно является только генератором кандидата. Он не может вернуть
`VerificationLevel` и не решает, истинен ли claim. `FormalProofTool` выполняет pipeline:

```text
ParsedClaim
  -> Lean4Translator.translate
  -> FormalProver.propose_proof
  -> assemble exact Lean source
  -> LeanProofChecker.check
  -> ExperimentResult
```

Весь handler вызывается через `ToolRegistry.execute -> run_tool_safely`. Реализация
`OpenAICompatibleFormalProver` подходит для опубликованных весов DeepSeek-Prover-V2 или
Goedel-Prover-V2, поднятых через vLLM/совместимый `/chat/completions` endpoint. Тяжёлый SDK
не добавлен. `LeanCLIProofChecker` запускает настраиваемую команду, обычно
`lake env lean`, и сам применяет subprocess timeout.

### Formal-схема в `ExperimentResult`

```python
class FormalAttempt(StrictBaseModel):
    translation: LeanTranslation
    candidate: FormalProofCandidate
    checker: LeanCheckResult
    assembled_lean_source: str
    accepted_by_lean: bool


class ExperimentResult(StrictBaseModel):
    # прежние поля сохранены
    formal_attempt: FormalAttempt | None = None
```

Статусы formal-попытки:

```python
ExperimentStatus.FORMAL_ACCEPTED
ExperimentStatus.FORMAL_REJECTED
```

Правило повышения жёсткое: `FORMAL` присваивается только если одновременно:

- status равен `FORMAL_ACCEPTED`;
- experiment level уже `FORMAL`;
- `accepted_by_lean is True`;
- checker вернул `accepted=True` и `return_code == 0`;
- SHA-256 фактического Lean source совпадает с checker artifact;
- повторная сборка source из translation + candidate байт-в-байт совпадает с проверенным
  source.

Отклонённый кандидат остаётся `UNCHECKED`; это не отрицательное свидетельство о claim.

### Регистрация без слома старого пути

```python
MathResearchAgent(
    config=AgentConfig(formal_enabled=True),
    formal_prover=prover,
    lean_checker=checker,
)
```

`formal_proof` добавляется в `recommended_tools` только когда флаг включён и оба dependency
реально переданы. Без них пишется `formal_backend_unavailable`, но исходный pipeline
продолжается. Default `formal_enabled=False`, поэтому прежние тесты и набор инструментов не
изменяются.

### Файлы

Новые:

- `math_research_agent/formal/provider.py`
- `math_research_agent/formal/translator.py`
- `math_research_agent/formal/checker.py`
- `math_research_agent/formal/tool.py`
- `math_research_agent/formal/__init__.py`
- `tests/test_formal_backend.py`

Изменённые:

- `core/schemas.py`
- `core/config.py`
- `core/agent_loop.py`
- `math_tools/verifier.py`
- `math_tools/tool_registry.py`
- `research/experiment_runner.py`
- `reports/markdown_report.py`

### Риски нарушения инвариантов

- **Слепое доверие полю `accepted` от prover.** Устранено разделением prover/checker.
- **Подмена theorem statement proof-кандидатом.** Кандидату разрешён только tactic term,
  начинающийся с `by`; imports/theorem/axiom/unsafe запрещены.
- **Неточная NL→Lean трансляция.** Translator намеренно поддерживает только консервативно
  типизированные divisibility и базовые polynomial inequalities; прочее получает
  `UNSUPPORTED`, а не приблизительный theorem.
- **Подмена или изменение Lean source после проверки.** Verifier повторно проверяет source
  hash и детерминированную сборку.
- **Зависший subprocess.** Внутренний subprocess timeout плюс внешний `run_tool_safely`.
- **Символическое доказательство названо formal.** Formal и symbolic ветки verifier разделены.

### Минимальные тесты

- Lean accepted -> `FORMAL`, `proof_available=True`.
- Lean rejected -> `UNCHECKED`, не proof.
- Forged `FORMAL` без checker artifact игнорируется.
- Изменённый после проверки source игнорируется.
- Exception prover -> structured `ERROR`.
- Полный agent loop повышает verdict до `PROVEN` только через checker.

---

## 2. Реальный LLMProvider через DI

### Сигнатуры конструкторов

```python
ProblemAnalyzer(
    llm_provider: LLMProvider | None = None,
    *,
    llm_enabled: bool = False,
    claim_parser: ClaimParser | None = None,
)

StrategySelector(
    llm_provider: LLMProvider | None = None,
    *,
    llm_enabled: bool = False,
)

HypothesisEngine(
    llm_provider: LLMProvider | None = None,
    *,
    llm_enabled: bool = False,
    min_candidates: int = 3,
    max_candidates: int = 5,
    claim_parser: ClaimParser | None = None,
)
```

Agent-level injection:

```python
MathResearchAgent(
    config=AgentConfig(llm_enabled=True),
    llm_provider=provider,
)
```

Каждый компонент имеет `llm_calls` и `last_llm_error`. Любая ошибка transport, JSON или
Pydantic validation приводит к прежнему rule-based результату. В default-конфигурации LLM
не вызывается.

### Структура prompt-шаблонов

Prompt не является свободным эссе. Все шаблоны сериализуются в стабильный JSON:

```json
{
  "protocol": "math-research-agent/structured-prompt-v1",
  "task": "generate_competing_hypotheses",
  "input": {"problem": "<ProblemSpec JSON>"},
  "constraints": [
    "Do not assign truth, proof, or refutation status.",
    "Sampled tests are never universal proofs.",
    "Symbolic verification is never called formal proof.",
    "Return between 3 and 5 genuinely competing hypotheses."
  ],
  "output_schema": "<Pydantic model_json_schema()>"
}
```

Отдельные task names:

- `analyze_math_problem` -> `ProblemAnalysisProposal`;
- `propose_verification_strategies` -> `StrategyProposalBatch`;
- `generate_competing_hypotheses` -> `HypothesisProposalBatch`;
- `revise_blocked_hypotheses` -> `HypothesisProposalBatch`.

Каждая LLM-гипотеза повторно создаётся через `Hypothesis.model_validate`, затем claim
парсится в `ParsedClaim` и сохраняется в metadata. Начальный batch обязан содержать 3–5
неповторяющихся claims; иначе весь batch отклоняется и используется детерминированная одна
гипотеза.

### Файлы

Новые:

- `llm/schemas.py`
- `llm/prompts.py`
- `llm/sync.py`
- `tests/test_llm_di_and_iteration.py`

Изменённые:

- `research/problem_analyzer.py`
- `research/strategy_selector.py`
- `research/hypothesis_engine.py`
- `core/config.py`
- `core/agent_loop.py`

### Риски

- **LLM сам сообщает truth.** Output schemas не содержат verdict/verification fields.
- **Невалидный extra field проходит дальше.** Все модели наследуют `extra="forbid"`.
- **Одна гипотеза маскируется как arena.** LLM-path требует минимум 3 кандидата.
- **Дубликаты создают ложную конкуренцию.** Дубликаты claim внутри batch отклоняются.
- **LLM outage ломает run.** Исключение локально ловится, сохраняется диагностикой и включает
  rule-based fallback.
- **Async provider вызывается из sync API.** `llm/sync.py` корректно выполняет coroutine даже
  при уже активном event loop, не меняя публичный sync `run()`.

### Минимальные тесты

- Успешный batch создаёт 3 Pydantic-гипотезы.
- Extra field в LLM analysis приводит к deterministic fallback.
- Prompt содержит protocol/task/schema constraints.
- `llm_enabled=False` не вызывает provider.

---

## 3. Iterative critic -> revise

### Новый алгоритм `MathResearchAgent.run()`

1. Создать `TaskState`, подключить audit logger.
2. Проанализировать problem и выбрать стратегии.
3. Создать initial hypotheses.
4. Начать iteration 0 и залогировать `agent_iteration_started`.
5. Запустить только hypotheses текущей итерации, соблюдая остаток `max_experiments`.
6. Запустить Verifier только для hypotheses, реально получивших experiments.
7. Обновить arena statuses.
8. Получить `CriticReport` только для hypotheses текущей итерации.
9. Записать `IterationRecord` и accounting.
10. Проверить stop conditions.
11. При blocking issues вызвать `HypothesisEngine.revise`, Pydantic-валидировать revisions,
    убрать точные дубликаты по fingerprint `(claim, route, tests)`.
12. Добавить revisions как новые hypotheses, не стирая старые evidence/counterexamples.
13. Повторить с iteration + 1.
14. Зафиксировать `RunMetrics`, затем собрать прежний `FinalReport`.

Default `iterative_refinement_enabled=False` выполняет ровно одну итерацию и останавливается
с `LINEAR_FALLBACK_COMPLETE`, то есть прежний линейный путь сохранён.

### Бюджеты и stop conditions

```python
class AgentConfig:
    iterative_refinement_enabled: bool = False
    max_iterations: int = 3
    max_experiments: int = 100
    max_run_seconds: float = 300.0
```

```python
class RunStopReason(StrEnum):
    LINEAR_FALLBACK_COMPLETE = "linear_fallback_complete"
    NO_BLOCKING_ISSUES = "no_blocking_issues"
    CLAIM_REFUTED = "claim_refuted"
    FORMAL_PROOF_ACCEPTED = "formal_proof_accepted"
    MAX_ITERATIONS = "max_iterations"
    EXPERIMENT_BUDGET_EXHAUSTED = "experiment_budget_exhausted"
    TIME_BUDGET_EXHAUSTED = "time_budget_exhausted"
    NO_REVISION_AVAILABLE = "no_revision_available"
    DUPLICATE_REVISION = "duplicate_revision"
```

`RunMetrics` содержит iterations, experiments, LLM calls, elapsed milliseconds и stop reason.
Каждая итерация отдельно хранит hypothesis ids, experiment ids, critic report id и число
blocking issues.

### Файлы

Новые схемы в `core/schemas.py`; основные изменения:

- `core/agent_loop.py`
- `core/task_state.py`
- `research/critic.py`
- `research/hypothesis_engine.py`
- `research/experiment_runner.py`
- `reports/markdown_report.py`
- `tests/test_llm_di_and_iteration.py`

### Риски

- **Повторное выполнение старых экспериментов.** Runner получает только current revisions.
- **Бесконечная критика старой гипотезы.** Critic фильтруется по hypothesis ids итерации.
- **Стирание отрицательных evidence.** Revisions добавляются, старые hypotheses неизменны.
- **Превышение budget внутри hypothesis.** Registry requests режутся до точного остатка.
- **Контрпример игнорируется ради revision.** `CLAIM_REFUTED` проверяется до revise.
- **Formal proof продолжает цикл.** `FORMAL_PROOF_ACCEPTED` немедленно останавливает его.
- **LLM недоступен.** Явная остановка `NO_REVISION_AVAILABLE`.

### Минимальные тесты

- Blocking initial batch -> revision -> повторный эксперимент -> no blocking.
- Только новые hypothesis ids присутствуют во второй iteration record.
- `max_experiments=1` никогда не даёт два результата.
- Refutation и formal acceptance останавливают цикл.
- Default linear mode сохраняет исходный результат и один проход.

---

## 4. Benchmark harness для miniF2F/Formal Conjectures

### Схема manifest

Внешние репозитории не vendored. Harness принимает JSONL, где каждая строка —
`BenchmarkCase`:

```python
class BenchmarkCase(StrictBaseModel):
    id: str
    source: str                  # "miniF2F" / "formal-conjectures"
    split: str = "test"
    problem_text: str
    expected_verdict: ClaimVerdict | None = None
    expected_level: VerificationLevel = VerificationLevel.UNCHECKED
    lean_file: str | None = None
    theorem_name: str | None = None
    tags: list[str] = []
    metadata: dict[str, Any] = {}
```

`load_mini_f2f_manifest(..., lean_root=...)` дополнительно проверяет существование
ссылочных `.lean` файлов в локальном clone miniF2F. Такой формат также подходит для
открытого Formal Conjectures/Erdős exporter.

### Runner

```python
BenchmarkRunner(
    agent_factory: Callable[[], MathResearchAgent],
    *,
    benchmark_name: str,
).run(cases: Iterable[BenchmarkCase]) -> BenchmarkReport
```

Каждый case запускается новым agent instance, чтобы state не протекал между примерами.
Exception одного case становится case-level error и не останавливает весь benchmark.

### Формат отчёта

`BenchmarkReport` намеренно не содержит `overall_accuracy`. Вместо этого:

```python
level_metrics: dict[str, VerificationLevelMetrics]
observed_level_counts: dict[str, int]
cases: list[BenchmarkCaseResult]
```

Для каждого уровня отдельно публикуются:

- `eligible_cases`: cases с именно этим `expected_level`;
- `attempted_cases`: cases без runtime error;
- `passed_cases`: `observed_level >= expected_level` и совпал optional verdict;
- `pass_rate`: `passed / eligible`, либо `null`, если bucket пуст.

JSON и Markdown writers находятся в `benchmark/runner.py`. CLI:

```bash
python scripts/run_benchmark.py subset.jsonl \
  --json benchmark-report.json \
  --markdown benchmark-report.md
```

### Файлы

- `math_research_agent/benchmark/schemas.py`
- `math_research_agent/benchmark/runner.py`
- `math_research_agent/benchmark/mini_f2f.py`
- `scripts/run_benchmark.py`
- `benchmarks/example_manifest.jsonl`
- `tests/test_benchmark_harness.py`

### Риски

- **Один aggregate score скрывает epistemic уровень.** Aggregate accuracy отсутствует.
- **FORMAL dataset label засчитывается symbolic решением.** Проверяется
  `observed_level >= expected_level`; symbolic < formal.
- **Case leakage.** Новый agent на каждый case.
- **Отсутствующий upstream Lean file незаметно пропускается.** miniF2F loader валидирует path.
- **Benchmark exception обрывает весь запуск.** Ошибка структурируется на уровне case.
- **Смешение refutation и support.** Optional expected verdict проверяется отдельно от level.

### Минимальные тесты

- SYMBOLIC и SAMPLED_TESTS buckets имеют независимые denominators/rates.
- В serialized report нет `overall_accuracy`.
- Markdown содержит все verification levels, включая пустой FORMAL bucket.
- Дубликаты case id и отсутствующие Lean files отклоняются.

---

## 5. Typed tool registry и tamper-evident audit log

### Typed registry

```python
@dataclass(frozen=True, slots=True)
class ToolContext:
    hypothesis: Hypothesis
    parsed_claim: ParsedClaim | None
    config: AgentConfig


class ToolHandler(Protocol):
    request_name: str
    tool_name: str

    def invoke(self, context: ToolContext) -> ExperimentResult: ...
    def timeout_seconds(self, config: AgentConfig) -> float: ...


class ToolRegistry:
    def register(self, handler: ToolHandler, *, replace: bool = False) -> None: ...
    def execute(
        self,
        request_name: str,
        context: ToolContext,
    ) -> tuple[ExperimentResult, float]: ...
```

`ExperimentRunner._run_requested_tools` больше не содержит `if/elif`: он строит один
`ToolContext` и делегирует каждый request registry. Неизвестный request становится
structured `SKIPPED`, исключение зарегистрированного handler — structured `ERROR` через
общий `run_tool_safely`.

Default registry содержит bounded divisibility, counterexample search, SymPy factorization,
algebra solve, inequality rewrite и опциональный formal handler.

### Audit-chain

```python
class AuditLogger(Protocol):
    def append(self, event_type: str, payload: dict[str, Any]) -> AuditRecord: ...
    def verify(self) -> AuditVerification: ...


HashChainAuditLogger(
    path: str | Path | None = None,
    *,
    hmac_key: bytes | None = None,
    key_id: str | None = None,
)
```

Каждый record содержит sequence, canonical timestamp/event/payload, previous hash,
algorithm, optional key id и event hash. Алгоритмы:

- SHA-256 — tamper evidence;
- HMAC-SHA-256 — tamper evidence плюс authenticity для держателя ключа.

JSONL пишется append mode; существующая цепочка при открытии полностью проверяется.
`TaskState.add_event` сначала сохраняет обычный event, затем зеркалит его в chain и добавляет
`audit_sequence`/`audit_hash`. При `audit_fail_closed=False` сбой audit sink не уничтожает
исследовательский run, но записывается как `audit_error`; для policy gateway можно включить
fail-closed.

Слой не зависит от LLM, SymPy, Lean или конкретного vendor API и может быть вынесен в MCP
Audit Proxy без изменений контракта. Tool calls уже проходят через общий event
`tool_call_logged`, содержащий tool, hypothesis, input/output, status, level, error и duration.

### Файлы

- `math_research_agent/math_tools/tool_registry.py`
- `math_research_agent/audit/hash_chain.py`
- `math_research_agent/audit/__init__.py`
- `research/experiment_runner.py`
- `core/task_state.py`
- `core/agent_loop.py`
- `tests/test_tool_registry_and_audit.py`

### Риски

- **Handler обходит safe wrapper.** Только `ToolRegistry.execute` запускает handler и всегда
  вызывает `run_tool_safely`.
- **Неизвестный tool падает.** Возвращается `SKIPPED`.
- **Audit log заменяет state log.** Он только зеркалирует; прежний `event_log` сохранён.
- **Редактирование старой строки незаметно.** Verify пересчитывает digest и links.
- **Простой hash не аутентифицирует автора.** Для deployment предусмотрен HMAC key/key id.
- **Ключ попадает в log.** Записывается только key id, не secret.
- **Повреждённый существующий JSONL дополняется.** Constructor сначала verify и отказывается
  открывать invalid chain.

### Минимальные тесты

- Custom typed handler выполняется без изменения runner.
- Unknown tool -> structured `SKIPPED`.
- Изменение payload старого record ломает verify на точной sequence.
- Все agent events, включая tool calls, имеют audit hashes.
- HMAC chain проверяется только с правильным ключом.

---

## Карта совместимости

- Исходные 54 теста проходят без изменений.
- Всего после добавления архитектурных тестов: 70 тестов.
- Новые features default-off, кроме typed registry, который воспроизводит прежний набор
  handler-ов и их имена.
- Новых runtime dependencies не добавлено: только существующие Pydantic и SymPy плюс Python
  standard library.
- Для реального FORMAL запуска внешне требуются: локальные/удалённые open-source prover
  weights/API и Lean 4 + Mathlib project. Они сознательно не входят в архив.

---

## Дополнение v0.3.0: swarm и память стратегий

Конкуренция гипотез, bounded swarm и hybrid vector/SQLite memory теперь реализованы как
feature-flagged слои. Подробные сигнатуры, схемы, ограничения и тесты находятся в
[`SWARM_AND_STRATEGY_MEMORY_RU.md`](SWARM_AND_STRATEGY_MEMORY_RU.md). Новые слои не меняют
правила epistemic promotion: memory является только planning prior, Arena leader не является
truth verdict, а `FORMAL` остаётся доступен только после принятия Lean.
