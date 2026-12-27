# Конкуренция гипотез, bounded swarm и память стратегий

## Что перенесено из предоставленных наработок

Из `swarm_layer.py` сохранена главная идея: это не «голосование мозгов», а конкуренция
типизированных гипотез через накопленные evidence score, rolling average, decay и adaptive
margin. Координатор не решает математическую истинность. Из `agent_spawner.py` сохранены
изоляция подзадач, ограничение параллелизма и структурированный результат каждого агента.
Из `vector_index.py` сохранены pluggable `embed_fn`/embedder, metadata, tags и фиксированные
векторные представления.

Код не копировался буквально, потому что исходные модули завязаны на SWILL `Subsystem`,
асинхронный lifecycle и общие world-model понятия. Вместо этого идеи адаптированы к
существующим Pydantic v2 схемам и epistemic-инвариантам Math Research Agent.

## 1. Bounded hypothesis swarm

Файл: `math_research_agent/research/hypothesis_swarm.py`.

```python
class HypothesisSwarm:
    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        *,
        llm_enabled: bool = False,
        agent_count: int = 3,
        max_concurrent: int = 3,
        hypotheses_per_agent: int = 1,
        timeout_seconds: float = 60.0,
        max_candidates: int = 12,
        claim_parser: ClaimParser | None = None,
    ) -> None: ...

    def generate(
        self,
        problem: ProblemSpec,
        *,
        strategies: list[Strategy] | None = None,
        memory_matches: list[StrategyMemoryMatch] | None = None,
    ) -> tuple[list[Hypothesis], SwarmSummary]: ...
```

Роли по умолчанию: `direct`, `falsifier`, `symbolic`, `case_splitter`, `formalizer`,
`memory_analyst`, `assumption_auditor`, `independent`.

Каждый агент:

1. получает отдельный `HypothesisGenerationContext`;
2. вызывает собственный `HypothesisEngine`;
3. возвращает только Pydantic-валидные `Hypothesis`;
4. при ошибке LLM переходит на детерминированный role-specific fallback;
5. не имеет доступа к `Verifier` и не может присвоить truth status.

`ThreadPoolExecutor` ограничивает одновременно работающих агентов. Coordinator timeout является
мягким дедлайном: Python не умеет безопасно убить уже выполняющийся thread, поэтому сетевой
LLM provider обязан иметь собственный transport timeout. Это явно не заменяет tool timeout.

## 2. Конкуренция гипотез

`EpistemicArena.compete(...)` формирует `CompetitionRound` и `ArenaStanding`:

```python
def compete(
    self,
    hypotheses: list[Hypothesis],
    *,
    round_index: int,
    critic_reports: list[CriticReport] | None = None,
) -> CompetitionRound: ...
```

Ranking учитывает status, максимальный реально полученный verification level, rolling score,
effective evidence и blocking critic issues. Поле называется `leader_hypothesis_id`, а не
«истинная гипотеза». Сам ranking не меняет `SUPPORTED` на `PROVEN`. `PROVEN` по-прежнему
возможен только через verifier result уровня `FORMAL`, подтверждённый Lean gatekeeper.

Каждый competition round добавляется в `TaskState.competition_rounds` и логируется событием
`hypothesis_competition_completed` с `ranking_assigns_truth=false`.

## 3. Векторная память успешных стратегий

Пакет: `math_research_agent/memory/`.

### Контракты

```python
class EmbeddingProvider(Protocol):
    @property
    def dimensions(self) -> int: ...

    @property
    def model_id(self) -> str: ...

    def embed(self, text: str) -> list[float]: ...


class StrategyMemory(Protocol):
    def remember(self, record: StrategyMemoryRecord) -> str: ...
    def search(self, query: StrategyMemoryQuery) -> list[StrategyMemoryMatch]: ...
    def count(self) -> int: ...
    def close(self) -> None: ...
```

### Исправление ограничения TF-IDF + SVD

В production рекомендуется внедрить `SentenceTransformerEmbedder` или свой math-aware
`EmbeddingProvider`. Он загружается лениво и не является обязательной зависимостью.

Dependency-free fallback `MathNormalizedHashEmbedder` не выдаётся за semantic model. Он нужен
для воспроизводимых тестов и локального режима. Перед stable feature hashing он нормализует
математические идентификаторы, поэтому `n^3-n` и `k^3-k` имеют одинаковое каноническое
представление.

```python
from math_research_agent.memory.embedding import SentenceTransformerEmbedder

embedder = SentenceTransformerEmbedder(
    "sentence-transformers/all-MiniLM-L6-v2"
)
```

Для специализированной модели достаточно реализовать тот же Protocol.

### Структурный и гибридный поиск

`SQLiteStrategyMemory` хранит:

- typed JSON всей записи;
- отдельные indexed columns: `domain`, `verification_level`, `claim_verdict`;
- нормализованные association tables для `tools` и `tags`;
- `metadata_json` для exact `metadata_equals` фильтра;
- fixed vector blob и `embedder_id`.

`StrategyMemoryQuery` поддерживает `domain`, `required_tools`, `required_tags`, `verdicts`,
`min_verification_level`, `metadata_equals`, `top_k`, `candidate_limit`, `min_similarity`.
Сначала SQLite уменьшает множество кандидатов, затем выполняется cosine ranking.

### Нет перестройки при add

В отличие от TF-IDF/SVD, embedding вычисляется только для новой записи. `remember()` имеет
амортизированную стоимость вставки и не перестраивает все старые векторы. Exact cosine scan
имеет O(n) стоимость запроса после SQL-фильтра. Для сотен тысяч записей можно добавить HNSW
adapter, реализующий `StrategyMemory`, без изменений `MathResearchAgent` или схем.

### Epistemic gate для записи

`StrategyMemoryService` сохраняет только:

- `SUPPORTED` с verifier level не ниже `strategy_memory_min_write_level` (по умолчанию
  `SYMBOLIC`);
- `PROVEN` после реально принятого Lean proof;
- `REFUTED` только при gatekeeper-валидированном контрпримере.

Sampled-only support не записывается как успешная стратегия. Извлечённая память всегда имеет
`memory_is_evidence=false`; она влияет только на strategy/hypothesis planning и должна заново
проходить инструменты и verifier.

## 4. Feature flags

```python
AgentConfig(
    swarm_enabled=True,
    swarm_agent_count=4,
    swarm_max_concurrent=2,
    swarm_hypotheses_per_agent=1,
    swarm_timeout_seconds=60.0,
    strategy_memory_enabled=True,
    strategy_memory_path="./data/strategy_memory.sqlite3",
    strategy_memory_top_k=5,
    strategy_memory_min_similarity=0.15,
    strategy_memory_min_write_level=VerificationLevel.SYMBOLIC,
)
```

Переменные окружения:

- `MRA_SWARM_ENABLED`
- `MRA_SWARM_AGENT_COUNT`
- `MRA_SWARM_MAX_CONCURRENT`
- `MRA_SWARM_HYPOTHESES_PER_AGENT`
- `MRA_SWARM_TIMEOUT_SECONDS`
- `MRA_SWARM_MAX_CANDIDATES`
- `MRA_STRATEGY_MEMORY_ENABLED`
- `MRA_STRATEGY_MEMORY_PATH`
- `MRA_STRATEGY_MEMORY_TOP_K`
- `MRA_STRATEGY_MEMORY_MIN_SIMILARITY`
- `MRA_STRATEGY_MEMORY_MIN_WRITE_LEVEL`

Все новые слои выключены по умолчанию; прежний linear rule-based путь сохранён.

## 5. Инварианты и защита

- LLM/swarm не выставляет truth status.
- Sampled tests не повышаются до universal proof.
- Symbolic support не называется formal proof.
- Только Lean-accepted exact source получает `FORMAL`.
- Невалидный контрпример не попадает в память и не рефутирует claim.
- Ошибка одного swarm-agent изолируется и становится `SwarmAgentRun.error`; остальные агенты
  продолжают работу.
- Ошибка memory recall/write становится `strategy_memory_error` в `event_log`.
- Все major transitions (`swarm`, `competition`, `memory recall/write`) записываются в
  `event_log` и, если включён audit logger, в tamper-evident hash chain.

## 6. Тесты

`tests/test_swarm_and_memory.py` проверяет:

1. alpha-renaming `n`/`k`;
2. hybrid SQL + vector filtering;
3. запрет записи sampled-only support;
4. сохранение валидированного counterexample route;
5. изоляцию malformed LLM ответа одного агента;
6. отсутствие promotion до `PROVEN` из Arena ranking;
7. интеграцию swarm + competition + reusable strategy memory между запусками.
