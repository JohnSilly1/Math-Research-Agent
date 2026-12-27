# Math Research Agent v0.11.3: исполняемые контракты синтеза ответа

## Первопричина

Старый цикл корректно работал для задач вида `prove that P`: утверждение `P` уже является
проверяемой гипотезой. Но задачи IMO вида `find all`, `find the minimum` и функциональные
уравнения требуют сначала синтезировать конкретный ответ. Система пропускала этот этап и
передавала исходный вопрос в `Hypothesis`, после чего `ClaimParser` закономерно возвращал
`unknown`, proof-search не имел среды, а verifier не получал экспериментов.

Это была не отдельная ошибка regex и не отсутствие одного тактического адаптера. Был нарушен
контракт между постановкой задачи, генерацией кандидатов и верификацией.

## Новый конвейер

```text
исходная задача
    ↓
ProblemDecomposer
    ↓
ResearchContract(task_kind, candidate_shape, required_obligations)
    ↓
LLM concrete candidate или deterministic bounded discovery
    ↓
CandidateValidator (запрет question echo)
    ↓
candidate_falsification + candidate_symbolic_check
    ↓
obligation-aware Verifier
    ↓
SUPPORTED / UNRESOLVED / REFUTED с честным verification level
```

### Типы задач

- `prove`: исходное утверждение остаётся допустимой гипотезой;
- `find_all`: нужны достаточность, необходимость и полнота;
- `optimize_min` / `optimize_max`: нужны глобальная граница и достижимость;
- `functional_equation`: нужны проверка семейств, side conditions и полнота;
- `solve_equation`: сохранён существующий проверенный solver path;
- `classify`: нужна явная исчерпывающая классификация.

## Защита от перефразирования вопроса

Для synthesis-задач обязательны:

- `candidate_answer`;
- декларативный `claim`;
- все `research_contract.required_obligations`;
- конкретный proof route;
- только зарегистрированные tool IDs.

Кандидат отклоняется, если он совпадает с исходным вопросом, начинается с `find`, `determine`,
`what`, `which` или заканчивается вопросительным знаком. При этом корректная фраза вроде
`the minimum possible value is ...` не считается вопросом.

## Поддержанные canary-адаптеры

### Floor-sum classification

Точный bounded-перебор открывает кандидат `{3}` на `1 <= N <= 80`. Перечисленные значения
проверяются точной целочисленной арифметикой. Полнота на всех положительных `N` не объявляется
доказанной; общий ответ остаётся на уровне `SAMPLED_TESTS` до доказательства необходимости и
полноты.

### Минимум по перестановкам

Для `a <= 12` внутреннее пространство перестановок оптимизируется точным bitmask assignment DP.
Получается кандидат `floor(log_2(a)) + 1`. Это исчерпывающе для каждого проверенного `a`, но лишь
выборочно по неограниченному параметру `a`, поэтому уровень остаётся `SAMPLED_TESTS`.

### Циклическое функциональное уравнение

Символьный кубический ansatz порождает семейства
`g(x)=2*x^3+c` и `g(x)=-2*x^3+c`. SymPy точно проверяет нулевой residual и нелинейность каждого
семейства. Но доказательство отсутствия других функций не построено, поэтому результат остаётся
`SYMBOLIC / unresolved`, а `candidate_completeness` явно отмечается как missing.

## Верификация по обязательствам

Уровень ответа определяется самым слабым обязательством. Например:

- symbolic sufficiency + sampled necessity + sampled completeness → `SAMPLED_TESTS`;
- symbolic candidate satisfaction без completeness → `SYMBOLIC`, но `supports_claim=false`;
- найденный и детерминированно подтверждённый mismatch → кандидат `REFUTED`.

Наличие красивого ответа LLM, отсутствие контрпримера или большой reasoning budget не являются
доказательством.

## Исправление swarm deadline

Python-поток с синхронным SDK нельзя безопасно убить. Ранее outer timeout мог вернуть fallback,
пока реальный DeepSeek-вызов продолжал расходовать API в фоне. Теперь:

- nominal swarm timeout автоматически поднимается минимум до бюджета двух provider-bounded calls
  (initial generation + contract repair) с запасом;
- queued workers отменяются;
- уже запущенные workers присоединяются (`join`), их поздний валидный результат сохраняется;
- после `generate()` не остаются фоновые provider calls;
- отчёт показывает `timeout_seconds`, `deadline_exceeded`, `late_completed_agents` и
  `background_calls_prevented`.

CLI получил `--swarm-timeout`; автоматическое согласование с provider timeout всё равно остаётся
защитой от несовместимой конфигурации.

## Установка

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[deepseek,dev]"
python -m pip show math-research-agent
```

Ожидаемая версия: `0.11.3`.

## Рекомендуемый повторный canary

```powershell
math-research-benchmark `
  ".\benchmarks\imo_canary_3.jsonl" `
  --name "imo-canary-3-deepseek-v0113-max" `
  --architecture-profile maximal `
  --state-dir ".\state\imo_canary_v0113_max" `
  --mode agent `
  --attempts 1 `
  --llm-provider deepseek `
  --deepseek-model "$env:DEEPSEEK_MODEL" `
  --deepseek-base-url "$env:DEEPSEEK_BASE_URL" `
  --deepseek-temperature none `
  --deepseek-max-tokens 16384 `
  --deepseek-json-mode prompt-only `
  --deepseek-thinking-mode model-default `
  --deepseek-reasoning-effort max `
  --deepseek-timeout 900 `
  --deepseek-max-retries 0 `
  --deepseek-max-concurrent 3 `
  --deepseek-max-api-requests 240 `
  --swarm-timeout 1900 `
  --proof-search-iterations 256 `
  --proof-search-timeout 120 `
  --max-run-seconds 2400 `
  --json ".\results\imo_canary_3_v0113_max.json" `
  --markdown ".\results\imo_canary_3_v0113_max.md" `
  --case-report-dir ".\results\imo_canary_3_v0113_max_cases"
```

`--swarm-timeout 1900` соответствует двум потенциальным 900-секундным structured calls с запасом.
На практике автоматическое согласование установит не меньший безопасный срок.

## Проверка сборки

- `pytest`: 178 passed, 4 external skipped;
- `compileall`: passed;
- deterministic IMO-canary: `{3}` / sampled, dyadic minimum / sampled, cubic families /
  symbolic partial;
- benchmark telemetry-only cases не считаются passes;
- live DeepSeek, live Lean, arXiv и NVIDIA NIM в offline-среде сборки не вызывались;
- Ruff в среде сборки отсутствовал.
