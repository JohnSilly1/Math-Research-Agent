# Негативное знание, калибровка confidence и verification cascade

## Статус

Этот слой добавлен в v0.4.0 и выключен по умолчанию. Старый линейный путь остаётся
полностью совместимым fallback-режимом.

Флаги:

- `negative_knowledge_enabled`
- `verification_cascade_enabled`

Главное epistemic-правило: successful memory и negative memory являются только planning
priors. Ни similarity, ни частота anti-pattern, ни лидер Arena не меняют truth status.

## 1. Структурированное негативное знание

Основная схема:

```python
class FailurePattern(StrictBaseModel):
    id: str
    claim_kind: str
    domain: MathDomain
    attempted_strategy: str
    failure_mode: str
    critic_issue_type: str
    tools_tried: list[str]
    why_it_failed: str
    avoidance_guidance: str
    source_hypothesis_id: str | None
    tags: list[str]
    metadata: dict[str, Any]
```

`NegativeKnowledgeService` извлекает паттерны из:

- blocking `CriticIssue`;
- structured tool `ERROR`;
- `FORMAL_REJECTED`;
- gatekeeper-валидированного контрпримера;
- evidence-adjusted `DEPRECATED`.

Неблокирующая заметка критика сама по себе не записывается как failure. Это предотвращает
засорение базы обычными epistemic caveats вроде «symbolic не formal».

### Обобщение причин

`RuleBasedFailureGeneralizer` превращает конкретный issue в повторно используемое правило.
Например, `sampled-only` становится:

> Do not infer a universal result from samples; prefer residue classes, symbolic identities,
> or a Lean-checked proof.

Интерфейс `FailureGeneralizer` допускает будущий LLM-generalizer, но текущая реализация
детерминирована, тестируема и не требует дополнительной модели.

### Хранилище

`SQLiteNegativeKnowledgeMemory` использует:

- SQL-фильтры по `domain`, `claim_kind`, `failure_mode`, `critic_issue_type`;
- отдельные индексы tools/tags;
- `metadata_equals`;
- cosine ranking после структурного pre-filter;
- тот же pluggable `EmbeddingProvider`, что и positive strategy memory.

Вставка нового паттерна не перестраивает весь индекс. Для больших корпусов можно реализовать
тот же Protocol поверх HNSW/FAISS.

### Prompt integration

`HypothesisGenerationContext` содержит одновременно:

```python
memory_hints: list[MemoryStrategyHint]
negative_hints: list[FailurePatternHint]
```

Structured prompt явно разделяет:

- `PREFER`: ранее успешные тактики;
- `AVOID`: структурно похожие причины провала;
- оба набора не являются evidence для текущей задачи.

## 2. Confidence как search resource

`Hypothesis.confidence` калибруется только из deterministic evidence и critic state.
LLM не сообщает и не устанавливает это значение.

Базовая шкала:

| Evidence | Confidence |
|---|---:|
| UNCHECKED | 0.50 |
| SAMPLED_TESTS | 0.62 |
| BOUNDED_EXHAUSTIVE | 0.72 |
| SYMBOLIC | 0.78 |
| FORMAL | 1.00 |

Дополнительные ограничения:

- валидированный counterexample → `0.0`;
- все tool results unusable/error → максимум `0.15`;
- blocking critic issue → максимум `0.20`;
- Lean rejection не уничтожает независимую symbolic support → максимум `0.76`.

## 3. EVI/UCB allocator

Основная action-схема:

```python
class VerificationAction(StrictBaseModel):
    hypothesis_id: str
    request_name: str
    from_level: VerificationLevel
    target_level: VerificationLevel
    estimated_cost: int
    allocated_units: int
    confidence: float
    expected_value_of_information: float
    priority_score: float
    ucb_bonus: float
    exploration: bool
    reason: str
```

Расчёт:

```text
EVI = p * (1 - p)
base_priority = EVI / cost
priority = base_priority + UCB_bonus
```

Стоимость по умолчанию:

| Stage | Units |
|---|---:|
| counterexample search | 1 |
| critic review | 2 |
| bounded sample | 5 |
| symbolic | 20 |
| formal Lean | 100 |

`epsilon` обеспечивает bounded exploration, UCB даёт бонус менее исследованным гипотезам.
Random generator seeded, поэтому тесты и benchmark runs воспроизводимы.

Важно: стоимость stage не равна verification level. Проверка `-100..100` для утверждения над
всеми целыми остаётся `SAMPLED_TESTS`, даже если её budget cost равен 5.

## 4. Verification cascade

```text
counterexample search
  -> validated counterexample: REFUTED, early exit
  -> otherwise bounded sample
  -> error/counterexample: early exit
  -> otherwise symbolic check
  -> verifier confidence calibration
  -> critic gate
  -> blocking issue: no Lean
  -> clean + SYMBOLIC + confidence threshold + budget: Lean attempt
  -> Lean accepted: FORMAL / PROVEN
  -> Lean rejected: retain independent SYMBOLIC support, no promotion
```

Каждый allocation, spend, early exit, confidence calibration и critic gate записывается в
`event_log`; при включённом audit logger они также входят в hash chain.

## 5. Hard budgets и stop conditions

`ComputeBudgetSummary` хранит:

- total/spent/remaining units;
- append-only typed ledger entries;
- stage, hypothesis, status и experiment id.

Если budget исчерпан до critic review, создаётся structured blocking `CriticIssue`.
Formal proving без critic gate запрещён.

## 6. Benchmark calibration

`BenchmarkCaseResult` теперь содержит:

- `compute_units_spent`;
- `formal_attempted`.

`VerificationLevelMetrics` дополнительно сообщает total/mean compute units по каждому
verification bucket. Общая accuracy по-прежнему не вычисляется. Это позволяет подбирать:

- `budget_evi_threshold`;
- `formal_min_confidence`;
- epsilon/UCB coefficient;
- stage costs;

на validation split, не смешивая solve rate разных evidence levels.

## 7. Инварианты

1. LLM не устанавливает truth status или calibrated confidence.
2. Negative memory не является доказательством ложности новой задачи.
3. Sampled/bounded-window evidence не становится universal proof.
4. Symbolic support не называется formal proof.
5. Counterexample проходит отдельный gatekeeper.
6. Tool exception становится structured `ERROR`.
7. Lean rejection не понижает уже полученную независимую symbolic support.
8. `FORMAL` появляется только при реальном Lean acceptance.
9. Все major transitions записываются в `event_log` и optional audit chain.

## 8. Environment variables

- `MRA_NEGATIVE_KNOWLEDGE_ENABLED`
- `MRA_NEGATIVE_KNOWLEDGE_PATH`
- `MRA_NEGATIVE_KNOWLEDGE_TOP_K`
- `MRA_NEGATIVE_KNOWLEDGE_MIN_SIMILARITY`
- `MRA_VERIFICATION_CASCADE_ENABLED`
- `MRA_COMPUTE_BUDGET_UNITS`
- `MRA_BUDGET_EVI_THRESHOLD`
- `MRA_BUDGET_EXPLORATION_EPSILON`
- `MRA_BUDGET_UCB_COEFFICIENT`
- `MRA_BUDGET_RANDOM_SEED`
- `MRA_COUNTEREXAMPLE_COST_UNITS`
- `MRA_CRITIC_COST_UNITS`
- `MRA_BOUNDED_COST_UNITS`
- `MRA_SYMBOLIC_COST_UNITS`
- `MRA_FORMAL_COST_UNITS`
- `MRA_FORMAL_MIN_CONFIDENCE`
- `MRA_CASCADE_REQUIRE_SYMBOLIC_BEFORE_FORMAL`
