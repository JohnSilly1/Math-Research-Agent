# Math Research Agent v0.8.0: DAG/PUCT, conjectures, literature и self-play

## Статус реализации

Версия 0.8.0 добавляет **проверяемый фундамент AlphaZero-style поиска**, но не заявляет универсальный автоматический решатель IMO.

Реализовано:

- transposition-aware `ProofDAG`;
- PUCT/MCTS с edge-local statistics;
- выбранный-путь-only backpropagation;
- дедупликация канонических состояний;
- cycle avoidance;
- лимиты по итерациям, времени, глубине, узлам, рёбрам и branching factor;
- typed environment protocol для математических переходов;
- детерминированный адаптер для универсальной делимости целочисленного полинома;
- интеграция proof-search результата в `ExperimentResult` и общий verifier;
- trace events `proof_search_transition`;
- dependency-free policy/value baselines;
- bounded self-play loop;
- безопасный генератор conjecture candidates;
- защищённый arXiv Atom client и отдельный literature store.

Не реализовано и не симулируется:

- универсальное применение Lean tactics к произвольному proof state;
- LeanDojo/Lean RPC state extraction;
- нейросетевой proof search уровня AlphaProof;
- доказательство новизны автоматически найденной гипотезы;
- автоматическое использование статей как математического evidence;
- fine-tuning большой LLM.

## Почему исходный набросок MCTS требовал переработки

### Тактика должна находиться на ребре

В наброске `tactic` хранилась в `ProofNode`. Это неверно для DAG: один и тот же канонический узел может иметь несколько родителей и быть достигнут разными тактиками. В v0.8.0 тактика и статистика находятся в `ProofEdge`.

### Статистика должна быть локальной для ребра

`visit_count`, `Q` и prior на самом узле смешивают разные решения разных родителей. В v0.8.0 каждый parent-action-child edge имеет собственные:

- `visit_count`;
- `value_sum`;
- `q_value`;
- `prior`.

### Backpropagation нельзя делать по всем родителям

Рекурсивное обновление всех `parent_ids`:

- многократно учитывает один rollout;
- может экспоненциально разрастаться;
- небезопасно при цикле;
- не соответствует выбранной траектории MCTS.

В v0.8.0 обновляется только путь, реально выбранный на текущей итерации.

### UUID не создаёт DAG

Если каждый successor всегда получает новый UUID, одинаковые состояния не объединяются. В v0.8.0 среда обязана вернуть стабильный `ProofState.key`, а `ProofDAG` содержит transposition table `state_key -> node_id`.

### «Не найдено противоречие» не означает «переход корректен»

Возврат `True` после неуспешной проверки смешивал три состояния:

- verified;
- unknown;
- invalid.

Теперь `TransitionResult` явно содержит:

- `outcome`;
- `verified`;
- `reward`;
- `reason`;
- `certificate`.

### MCTS не может работать с произвольной строкой

Строка вида `"⊢ ..."` сама по себе не proof state. Нужна среда, которая умеет:

1. перечислить допустимые действия;
2. применить действие;
3. проверить successor;
4. построить канонический ключ;
5. определить terminal outcome.

Поэтому в v0.8.0 введён `ProofSearchEnvironment`. Первый реальный адаптер поддерживает делимость и проверяет переходы через SymPy и полное исчерпание классов вычетов.

## PUCT вместо UCB + произвольный prior

Используется оценка вида:

```text
Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
```

Prior нормализуется после:

- удаления дубликатов;
- action masking;
- ограничения branching factor.

## Интеграция с epistemic layer

DAG не заменяет `EpistemicArena`.

- Arena сравнивает целые гипотезы и evidence.
- DAG исследует последовательности локальных действий внутри одного поддерживаемого proof environment.

Proof search не получает право самостоятельно назначать `FORMAL`. Детерминированный residue certificate может дать только `SYMBOLIC`. `FORMAL` по-прежнему требует реального Lean checker.

## Запуск

Одна задача:

```powershell
math-research-agent `
  "Prove that n^3 - n is divisible by 6 for every integer n." `
  --proof-search `
  --proof-search-iterations 128 `
  --proof-search-timeout 10 `
  --proof-search-max-modulus 128 `
  --profile
```

Benchmark:

```powershell
math-research-benchmark `
  ".\benchmarks\imo_bench_pilot_10.jsonl" `
  --mode agent `
  --proof-search `
  --json ".\results\proof_search.json" `
  --markdown ".\results\proof_search.md"
```

Для неподдерживаемого вида утверждения proof search возвращает `UNSUPPORTED`, а обычный pipeline продолжает работу.

## Conjecture Generator

Исходный random-expression код был опасен по качеству:

- unary и binary operations смешивались;
- создавались нулевые знаменатели;
- `float(evalf(50))` уничтожало заявленную 50-digit precision;
- одно числовое значение ошибочно использовалось как сигнал тождества;
- `simplify` мог получать бесконтрольно большие деревья;
- фильтр тривиальности почти ничего не фильтровал.

Новая реализация использует:

- ограниченную типизированную грамматику;
- фиксированный seed;
- depth/operation/time budgets;
- guarded division;
- exact canonical checks;
- несколько рациональных sample points;
- SymPy high precision без преобразования в binary float;
- разные типы `EXACT_IDENTITY` и `NUMERIC_COINCIDENCE`;
- обязательное предупреждение, что candidate не доказывает новизну.

Запуск:

```powershell
math-research-conjectures `
  --expressions 2000 `
  --seed 0 `
  --max-depth 4 `
  --max-operations 30 `
  --output ".\results\conjectures.jsonl"
```

## arXiv

Новый `ArxivClient` использует:

- HTTPS;
- явный User-Agent;
- timeout;
- минимальный интервал между запросами;
- Retry-After/429/5xx backoff;
- лимит размера ответа;
- защиту от DTD/entity payloads;
- defensive parsing отсутствующих полей.

Статьи хранятся в отдельном `SQLiteLiteratureStore`. Они не смешиваются с successful strategy memory и всегда помечаются `planning_context_only=true`.

## Synthetic traces и маленькие модели

Audit log сам по себе не содержит корректный RL dataset. Для обучения нужны явные переходы:

```text
state, legal action, next_state, verified, terminal, reward
```

Agent теперь пишет `proof_search_transition` events. `load_proof_transitions()` извлекает их из raw event JSONL или hash-chain audit JSONL и рассчитывает discounted returns.

Вместо обязательного PyTorch добавлены CPU-baselines:

- `LinearPolicyModel`: hashed multiclass softmax с legal-action mask;
- `LinearValueModel`: hashed logistic value model;
- JSON serialization;
- bounded SGD;
- `GuidedEnvironment` для подмешивания policy prior/value estimate в PUCT;
- `SelfPlayLoop`: search → trace → train.

Value model прогнозирует вероятность успешного разрешения episode, а не истинность утверждения. `UNCHECKED` не маркируется как ложь.

Обучение:

```powershell
math-research-train-search `
  ".\audit\run.jsonl" `
  --output-dir ".\models" `
  --epochs 25 `
  --dimensions 512
```

## Текущая граница применимости

Детерминированный proof-search adapter сейчас узкий. Это сделано намеренно: лучше честный рабочий адаптер для одного класса задач, чем универсальный текстовый MCTS, который перемещается между непроверенными строками.

Следующий технически правильный шаг для общего Lean proof search:

1. Lean RPC/LeanDojo adapter;
2. канонический сериализованный proof state;
3. tactic application через реальный Lean;
4. child goals из Lean, а не из LLM;
5. LLM только предлагает tactics;
6. policy/value обучаются на Lean-verified traces.
