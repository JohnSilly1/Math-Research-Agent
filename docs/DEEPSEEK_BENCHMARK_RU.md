# DeepSeek-compatible LLM и benchmark workflow

## Статус совместимости

Интеграция использует OpenAI-compatible `chat.completions` API, но **не фиксирует** текущий
идентификатор модели, тарифы, бесплатные кредиты или vendor-specific thinking-параметр. Эти
данные меняются независимо от репозитория. Перед запуском возьмите точный model id и актуальные
параметры из своей панели/документации endpoint.

Поэтому `DeepSeekProvider` требует явный `model`. Значение `deepseek-v4-pro` можно передать,
только если именно такой идентификатор реально опубликован вашим endpoint.

## Установка

```bash
python -m pip install -e ".[deepseek,dev]"
export DEEPSEEK_API_KEY='...'
export DEEPSEEK_MODEL='точный-model-id-из-endpoint'
```

API-ключ не принимается CLI-флагом, чтобы не попадать в shell history. Можно использовать файл:

```bash
chmod 600 ~/.config/mra/deepseek.key
printf '%s' "$DEEPSEEK_API_KEY" > ~/.config/mra/deepseek.key
unset DEEPSEEK_API_KEY
```

## Python API

```python
import os

from math_research_agent.core.agent_loop import MathResearchAgent
from math_research_agent.core.config import AgentConfig
from math_research_agent.llm.deepseek_provider import DeepSeekProvider

provider = DeepSeekProvider(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    model=os.environ["DEEPSEEK_MODEL"],
    temperature=0.3,
    max_tokens=4096,
    thinking_mode="model-default",
    json_mode="auto",
    max_concurrent_requests=3,
)
agent = MathResearchAgent(
    AgentConfig(llm_enabled=True),
    llm_provider=provider,
)
try:
    report = agent.run(
        "Prove that n^3 - n is divisible by 6 for every integer n."
    )
finally:
    provider.close()
```

`DeepSeekProvider` реализует существующий structural `LLMProvider` Protocol; отдельного наследования
или изменения verifier policy не требуется.

## Одна задача с LLM planning

```bash
math-research-agent \
  "Prove that n^3 - n is divisible by 6 for every integer n." \
  --llm-provider deepseek \
  --deepseek-model "$DEEPSEEK_MODEL" \
  --deepseek-temperature 0.3 \
  --deepseek-max-tokens 4096 \
  --deepseek-thinking-mode model-default \
  --profile \
  --metrics-json run.json
```

CLI автоматически включает `llm_enabled`. При transport/schema error каждый компонент сохраняет
детерминированный fallback. Если конкретная reasoning-модель запрещает temperature, передайте
`--deepseek-temperature none`, и параметр не будет отправлен.

### Thinking mode

Безопасный default — `model-default`: adapter не отправляет неподтверждённый vendor-параметр и
полагается на поведение выбранного model id.

Если ваш endpoint документирует объект `extra_body.thinking`, его можно включить явно:

```bash
--deepseek-thinking-mode extra-body \
--deepseek-thinking-budget 2048
```

Reasoning content:

- не возвращается в agent logic;
- по умолчанию не записывается в лог;
- в telemetry остаются только длина и SHA-256 digest;
- reasoning tokens учитываются отдельно, если endpoint их сообщает;
- optional callback для сохранения trace существует только в Python API и должен использоваться
  с учётом приватности.

### JSON mode

- `auto`: сначала `response_format=json_object`, затем один prompt-only fallback только при
  совместимой HTTP 400 ошибке;
- `response-format`: без fallback;
- `prompt-only`: schema остаётся в prompt, vendor JSON mode не запрашивается.

`auto` может сделать второй платный запрос. Для строго воспроизводимого бюджета заранее проверьте
endpoint и выберите один фиксированный режим.

## DeepSeek как formal candidate generator

LLM может генерировать только непроверенный proof term. Реальный Lean обязателен:

```bash
math-research-agent \
  "Prove that x^2 >= 0." \
  --llm-provider deepseek \
  --deepseek-model "$DEEPSEEK_MODEL" \
  --llm-formal \
  --lean-command "lake env lean" \
  --lean-project-dir /path/to/mathlib-project
```

Перед LLM-вызовом CLI выполняет `LeanCLIProofChecker.probe()`. Если Lean недоступен, запуск
останавливается до расходования API. `FORMAL` присваивается только при реальном Lean exit code 0.

## Agent benchmark с несколькими запусками

```bash
export MRA_SWARM_ENABLED=1
export MRA_SWARM_AGENT_COUNT=4
export MRA_SWARM_MAX_CONCURRENT=3
export MRA_ITERATIVE_REFINEMENT=1
export MRA_VERIFICATION_CASCADE_ENABLED=1
export MRA_NEGATIVE_KNOWLEDGE_ENABLED=1
export MRA_STRATEGY_MEMORY_ENABLED=1

math-research-benchmark benchmarks/my_subset.jsonl \
  --mode agent \
  --attempts 5 \
  --llm-provider deepseek \
  --deepseek-model "$DEEPSEEK_MODEL" \
  --llm-formal \
  --lean-command "lake env lean" \
  --lean-project-dir /path/to/mathlib-project \
  --json agent-full.json \
  --markdown agent-full.md
```

Отчёт содержит:

- success@k на уровне задачи;
- pass rate отдельных попыток;
- pass rate по каждому expected verification level;
- prompt/completion/reasoning/cache tokens;
- API request count;
- runtime и compute units;
- все отдельные запуски без скрытия ошибок.

По умолчанию CLI запрещает `--attempts > 1` при persistent strategy/negative memory, потому что
последующий запуск увидел бы знания предыдущего и перестал бы быть изолированным. Для ablation с
намеренно общей памятью нужен явный `--allow-shared-memory-across-attempts`.

`success_at_k` здесь означает «хотя бы одна из реально выполненных k попыток прошла». Это не
несмещённая статистическая оценка pass@k из большего пула samples.

## Raw formal baseline

Для сравнения с полным агентом используйте режим, который пропускает planning/swarm/memory:

```bash
math-research-benchmark benchmarks/my_subset.jsonl \
  --mode raw-formal \
  --attempts 1 \
  --llm-provider deepseek \
  --deepseek-model "$DEEPSEEK_MODEL" \
  --lean-command "lake env lean" \
  --lean-project-dir /path/to/mathlib-project \
  --json raw-formal.json \
  --markdown raw-formal.md
```

Для miniF2F-подобного набора лучше хранить точную Lean theorem declaration в manifest:

```json
{"id":"case-1","source":"miniF2F","problem_text":"...","expected_level":5,"expected_verdict":"proven","theorem_name":"case_1","lean_statement":"theorem case_1 (n : ℤ) : (6 : ℤ) ∣ n^3 - n","lean_imports":["Mathlib"]}
```

`lean_statement` не должен содержать `:=` или proof body. Если поле отсутствует, используется
консервативный встроенный translator, который поддерживает только ограниченный набор claim kinds.

## Ограничение расходов

Provider поддерживает общий request cap:

```bash
--deepseek-max-retries 0 \
--deepseek-max-api-requests 100
```

При включённом cap `max_retries` обязан быть 0, иначе SDK-level retries могли бы превысить
заявленный лимит. Учитывайте, что полный agent run обычно делает несколько LLM-вызовов на одну
задачу; `130 задач × 5 попыток` не равно 650 API requests.

Цена намеренно не зашита в код. Рассчитайте её по **актуальным** тарифам:

```bash
math-research-cost agent-full.json \
  --input-per-million CURRENT_INPUT_PRICE \
  --cached-input-per-million CURRENT_CACHED_PRICE \
  --output-per-million CURRENT_OUTPUT_PRICE \
  --json cost-estimate.json
```

Completion tokens уже обычно включают reasoning tokens, поэтому estimator не добавляет reasoning
повторно.

## Проверки

Контрактные mock-тесты:

```bash
python -m pytest -q tests/test_deepseek_provider.py tests/test_deepseek_integration.py
```

Один opt-in live API contract test:

```bash
MRA_RUN_EXTERNAL_DEEPSEEK_TESTS=1 \
DEEPSEEK_API_KEY='...' \
DEEPSEEK_MODEL='точный-model-id' \
python -m pytest -q tests/test_real_deepseek_external.py -m external
```

Live-тест делает один короткий JSON-вызов и не проверяет качество математического решения.
Полноценное качество измеряется только вашим benchmark manifest и реальным Lean backend.

## v0.11.2: reasoning effort и архитектурный профиль

`--deepseek-reasoning-effort low|medium|high|max` отправляется только при явном указании и только
как OpenAI-compatible `extra_body` passthrough. Это позволяет тестировать endpoint/model, который
документирует такие уровни, не меняя default request shape для остальных DeepSeek-compatible API.

Benchmark CLI использует `--architecture-profile research` по умолчанию. Для полного swarm-прогона
нужно явно выбрать `--architecture-profile maximal`. Отчёт сохраняет активные компоненты и
`profile_integrity`, поэтому сравнение режимов больше не зависит от скрытых environment flags.
