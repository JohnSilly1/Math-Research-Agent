# Math Research Agent v0.11: frontier exploration и open-problem workspace

## Назначение

v0.11 добавляет режим исследования, в котором система не притворяется, что открытая проблема —
это обычная задача с быстрым `QED`. Вместо этого создаётся постоянное рабочее пространство:

```text
открытая проблема
  -> проверяемый frontier утверждений
  -> bounded proof/refutation experiments
  -> новые подлеммы и boundary candidates
  -> cross-domain analogy proposals
  -> карты альтернативных research plans
  -> PersonalMathlib и audit/checkpoints
```

Ни отсутствие контрпримера, ни высокая LLM confidence, ни статья из arXiv не повышают
`VerificationLevel`. Статус `PROVED` появляется только после детерминированного сертификата или
реального Lean acceptance.

## 1. Lemma Frontier Search

`LemmaFrontierExplorer` работает только с уже admitted-леммами `PersonalMathlib`.

Поддерживаемые направления:

- `strengthen_conclusion`;
- `weaken_premise`;
- `generalize_domain`;
- `structural_neighbor`.

Детерминированный модификатор сейчас умеет сертифицировать усиление divisibility-вывода: если
родитель утверждает делимость на `m`, кандидат с тем же alpha-equivalent полиномом и модулем `k*m`
действительно является более сильным утверждением. Для неподдерживаемых доменов LLM может
предложить кандидата, но отношение к родительской лемме останется `UNVERIFIED`.

Каждый кандидат проходит:

```text
relation check
  -> adversarial refutation search
  -> independent proof search
  -> certificate admission gate
  -> PersonalMathlib write
```

Кандидат, который просто пережил refutation budget, получает
`SURVIVED_NOT_PROVED`, а не `PROVED`.

Команда:

```powershell
math-research-frontier `
  --personal-mathlib .\state\personal_mathlib.sqlite `
  --statement "n^3 - n is divisible by 2 for every integer n" `
  --direction strengthen_conclusion `
  --max-candidates 5 `
  --max-modulus 512 `
  --output .\results\frontier.json
```

При подключённом LLM provider rule-based и LLM candidates объединяются, но admission остаётся
детерминированным.

## 2. Cross-Domain Analogy Engine

`StructuralSignatureExtractor` строит сигнатуру из:

- typed claim kind;
- квантора;
- математических объектов;
- операторов;
- инвариантов;
- proof obligations;
- ограниченного набора lexical terms.

`SQLiteLiteratureStore.search(..., excluded_domain=...)` исключает статьи из целевого домена.
Один structured LLM-call получает несколько foreign-domain papers и возвращает:

- конкретную технику источника;
- structural correspondence;
- шаги адаптации;
- falsification tests;
- риски;
- опциональную standalone hypothesis.

Любая гипотеза отдельно парсится и, при включённом stress test, проверяется dual proof/refutation
контуром. Сама аналогия всегда остаётся `planning_context_only`.

```powershell
math-research-analogies `
  "Prove that n^3 - n is divisible by 6 for every integer n." `
  --literature-store .\state\literature.sqlite `
  --domain number_theory `
  --top-k 5 `
  --stress-test `
  --llm-provider deepseek `
  --deepseek-model "$env:GLM_MODEL" `
  --deepseek-base-url "$env:GLM_BASE_URL" `
  ...
```

До появления отдельного `GLMProvider` прямой GLM endpoint используется через существующий
OpenAI-compatible transport; поэтому telemetry provider name будет `deepseek-openai-compatible`.

## 3. Open Problem as Environment

`OpenProblemWorkspace` — SQLite-граф с четырьмя основными сущностями:

- `OpenProblemDefinition`;
- `FrontierNodeRecord`;
- `FrontierEdgeRecord`;
- `ResearchPlanRecord`.

Узел хранит statement, status, priority, verification level, certificate и counterexample.
Pydantic-инварианты запрещают:

- `PROVED` ниже `SYMBOLIC`;
- `REFUTED` без валидированного counterexample payload.

Высокоуровневые действия:

- `attempt_proof`;
- `attempt_refutation`;
- `invent_sublemma`;
- `push_boundary`;
- `find_analogy`;
- `force_necessity`.

Open-problem environment намеренно не маскируется под обычный PUCT environment. Обычный PUCT при
expansion запускает все legal actions, что недопустимо для дорогих API/Lean экспериментов.
Вместо этого `OpenProblemResearchService` явно планирует bounded действия, а каждое proof/refutation
действие уже может запускать внутренний PUCT.

Создание workspace:

```powershell
math-research-open-problem `
  --workspace .\state\open_research.sqlite `
  init `
  --id demo `
  --title "Divisibility research map" `
  --statement "n^3 - n is divisible by 6 for every integer n" `
  --domain number_theory `
  --frontier "n^3 - n is divisible by 2 for every integer n" `
  --frontier "n^3 - n is divisible by 3 for every integer n"
```

Один bounded cycle:

```powershell
math-research-open-problem `
  --workspace .\state\open_research.sqlite `
  run `
  --problem-id demo `
  --max-actions 10 `
  --iterations 256 `
  --timeout 60 `
  --personal-mathlib .\state\personal_mathlib.sqlite `
  --enable-lemma-invention `
  --enable-frontier-push `
  --enable-necessity `
  --output .\results\open_cycle.json
```

Просмотр:

```powershell
math-research-open-problem `
  --workspace .\state\open_research.sqlite `
  status `
  --problem-id demo
```

## 4. Adversarial Forcing

`AdversarialForcer` различает две вещи, которые нельзя смешивать:

1. **Логическое следствие:** есть проверенный proof `open_problem -> lemma`.
2. **Структурный bottleneck:** лемма находится во всех активных планах текущего workspace.

Второе не является математической необходимостью. Поэтому статусы разные:

- `LOGICAL_CONSEQUENCE`;
- `CURRENT_PLAN_BOTTLENECK`;
- `ALTERNATIVE_VERIFIED`;
- `REFUTED`;
- `UNKNOWN`.

Если найден полностью verified plan без леммы, она получает `ALTERNATIVE_VERIFIED` и пониженный
planning priority.

## 5. Lean performance wall

Архитектурная стена реальных Lean proof states была пересечена в v0.10: applicability, child goals
и terminal acceptance вычисляет Lean, а не Python string simulator.

v0.11 добавляет `SQLiteLeanTacticCache` и `CachingLeanTacticDriver`:

- ключ включает exact translation, ordered tactic prefix и checker fingerprint;
- кэшируются только детерминированные результаты;
- timeout/unavailable не кэшируются;
- cache hit не может повысить verification level — он воспроизводит ранее полученное observation;
- final exact source по-прежнему проходит обычный formal gate.

```powershell
math-research-lean-search `
  "Prove that n - n is divisible by 1 for every integer n." `
  --lean-command "lake env lean" `
  --lean-project-dir .\lean_project `
  --lean-cache .\state\lean_prefix_cache.sqlite `
  --iterations 256 `
  --timeout 180
```

Persistent Lean server/RPC остаётся заменяемым `LeanTacticDriver`, но не нужен для soundness.
Кэш уже устраняет повторную компиляцию transposed prefixes между запусками и позволяет полевым
испытаниям возобновлять дорогой поиск.

## Эпистемические гарантии

- Open-problem root не считается истинным.
- Frontier node без proof certificate остаётся OPEN/SURVIVED/BLOCKED.
- Не найденный counterexample не является положительным evidence.
- Literature/analogy не является evidence.
- LLM-generated lemma не admitted без independent proof.
- Plan bottleneck не называется mathematical necessity.
- `SYMBOLIC` не называется `FORMAL`.
- Lean source с `sorry`/`admit` не admitted.
