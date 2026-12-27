# Math Research Agent v0.10.0: lemma actions, stress testing, proof schemas и Lean tactic-state bridge

## 1. Зачем понадобилась версия 0.10

Версия 0.9 уже содержала DAG/PUCT, dual proof/refutation search, hierarchical sketches,
изобретение промежуточных лемм, PersonalMathlib и reflective curriculum. Однако эти
компоненты ещё не образовывали полный цикл накопления и повторного применения знания:

- сохранённая лемма не была полноценным действием PUCT;
- invented lemma могла пройти локальную проверку, но не проходила отдельную adversarial фазу;
- proof compression извлекал конкретные action sequences, но не параметризованные схемы;
- формальный backend проверял готовый proof term, но не предоставлял реальную среду переходов
  по Lean proof states;
- не было обучаемого фильтра, который использует историю отклонённых Lean-тактик.

v0.10 закрывает эти разрывы, не ослабляя главный инвариант проекта: retrieval, LLM, schema
library и neural critic могут управлять поиском, но не определяют математическую истинность.

## 2. Lemma-as-Action Retrieval

### 2.1. Что стало действием

`LemmaRetriever` читает подтверждённые записи `PersonalMathlib`, извлекает кандидатов по
лексическому сходству и затем применяет обязательный структурный gate. Если сохранённая лемма
не унифицируется с текущей целью, действие вообще не появляется в action space.

Исполнимое действие содержит:

```text
lemma_key
statement
binding
retrieval_score
stored_verification_level
fresh_certificate
```

Пример связывания:

```text
Stored:  n^3 - n is divisible by 6 for every integer n
Target:  k^3 - k is divisible by 6 for every integer k
Binding: {n -> k}
```

### 2.2. Почему similarity недостаточно

Cosine similarity используется только как candidate generator. Перед созданием
`invoke_lemma:*` система:

1. повторно парсит сохранённое утверждение;
2. парсит текущую цель;
3. проверяет вид утверждения, модуль и структуру выражения;
4. вычисляет допустимую подстановку переменных;
5. перестраивает сертификат уже для текущей цели;
6. заново валидирует сертификат.

Следовательно, похожий текст не может автоматически стать proof action.

### 2.3. PUCT-интеграция

`LemmaActionEnvironment` декорирует любой совместимый `ProofSearchEnvironment`:

```text
base legal actions
+ top-k structurally applicable lemma actions
= bounded PUCT action space
```

Успешный вызов леммы имеет terminal outcome `PROVED` только потому, что её математический
сертификат был заново воспроизведён для текущего состояния. Retrieval score влияет на prior,
но не на verification level.

`PersonalMathlib` теперь хранит статистику использования:

```text
attempts
successes
failures
last_state_key
last_reason
```

Она влияет только на ранжирование будущих вызовов.

## 3. Adversarial Lemma Stress-Testing

### 3.1. Отдельная фаза допуска

`LemmaStressTester` запускается перед admission invented lemma:

```text
candidate lemma
    -> known-rejection lookup
    -> bounded refutation search
    -> validated counterexample gate
    -> consistency/admissibility checks
    -> independent proof search in minimal context
    -> admit / reject / weaken
```

Отсутствие контрпримера не является доказательством. Лемма допускается лишь после отдельного
положительного proof result с проверяемым terminal certificate.

### 3.2. Weakening

Для поддерживаемых divisibility claims реализовано детерминированное ослабление. Если

```text
P(n) is divisible by m
```

опровергнуто, система рассматривает собственные делители `m`, начиная с сильнейших, и для
каждого кандидата снова выполняет независимый proof search. Например, ложная лемма о делимости
на 12 может породить проверяемый кандидат о делимости на 6.

Система не просит LLM просто переписать ложную лемму и не доверяет ослаблению без сертификата.

### 3.3. Negative reuse

Подтверждённые отказы записываются в `lemma_rejections`. Повторное предложение известной
ложной формулировки отсекается до нового дорогого поиска.

## 4. Abstract Proof Schema Mining

### 4.1. Отличие schema от macro

Macro — конкретная последовательность действий. Schema — параметризованный структурный
паттерн с условиями применимости:

```text
pattern
preconditions
postconditions
parameters
occurrences
distinct_problems
confidence
```

Числа и конкретные lemma identifiers абстрагируются в роли параметров. Схема допускается в
библиотеку только после повторения на нескольких разных задачах.

### 4.2. Mining pipeline

`ProofSchemaMiner`:

1. читает verified trace payloads из PersonalMathlib;
2. группирует трассы по абстрактной последовательности action kinds;
3. требует минимальное число повторений;
4. требует минимальное число различных постановок;
5. извлекает структурные preconditions из `ParsedClaim`;
6. собирает наблюдаемые параметры;
7. сохраняет `ProofSchema` в SQLite.

Примеры preconditions:

```text
claim_kind:divisibility
domain:integers
expression:polynomial
arity:univariate
polynomial_degree:3
modulus_factor_count:2
```

### 4.3. Использование

`ProofSchemaRetriever` ранжирует схемы по сочетанию:

- совпадения структурных preconditions;
- сходства с примерами задач;
- эмпирической confidence.

`SchemaGuidedEnvironment` только изменяет PUCT priors. Он не меняет transition result и не
создаёт evidence.

`SchemaAwareSketchGenerator` передаёт релевантные схемы LLM как planning context. Ответ всё
равно является непроверенным sketch DAG и затем исполняется через обычные проверяемые среды.

## 5. Neural Lean Critic

### 5.1. Данные

Каждая проверка tactic prefix может писать audit event:

```text
lean_tactic_attempt
```

Событие содержит state, tactic, accepted/solved, diagnostics и классифицированный тип ошибки.
`load_lean_attempts` умеет читать как прямой JSONL, так и payload из hash-chain audit log.

### 5.2. Модель

`LeanCriticMLP` — небольшая CPU-модель без обязательного PyTorch:

```text
hashed text features
-> dense hidden layer + tanh
-> sigmoid rejection probability
```

Она сериализуется в JSON и обучается обычным bounded SGD. Модель оценивает вероятность того,
что Lean отклонит пару `(proof state, tactic)`. Она не оценивает истинность теоремы.

### 5.3. Безопасное применение

`LeanCriticGate`:

- уменьшает prior рискованных действий;
- может отложить действия после достижения минимального объёма training data;
- сохраняет exploration escape hatch;
- никогда не помечает ветвь математически ложной;
- никогда не присваивает `FORMAL`.

Даже действие с высокой predicted error probability может быть оставлено в action space, если
иначе поиск потеряет все варианты.

## 6. Реальный Lean tactic-state bridge

### 6.1. Что именно реализовано

`LeanProofSearchEnvironment` превращает реальный Lean checker в среду PUCT. Состояние содержит:

```text
translation
current goals
tactic prefix
depth
checker diagnostics
```

Ребро — одна безопасная single-line Lean tactic.

`LeanCLITacticDriver` делает две проверки:

1. **Exact source** без placeholders. Если Lean принимает его, состояние terminal и может
   получить `PROVED`.
2. Если exact source оставляет цели, запускается **diagnostic source** с `trace_state` и
   явным `all_goals sorry`. Он используется только для получения proof state и проверки
   корректности префикса.

Успех diagnostic source никогда не считается доказательством.

### 6.2. Защита от `sorry`

Lean может завершиться с кодом 0 при наличии `sorry`, поэтому одного exit code недостаточно.
В v0.10:

- tactic boundary запрещает `sorry`, `admit`, declarations, imports и command syntax;
- `validate_formal_candidate` повторно проверяет proof term;
- `FormalProofTool` проверяет полностью собранный source;
- `PersonalMathlib.add_formal_lemma` не допускает placeholder source;
- final proof term ещё раз запускается через существующий независимый Lean checker.

`FORMAL` получается только при одновременном выполнении условий:

```text
exact source accepted
return_code == 0
source contains no sorry/admit
normal FormalProofTool gate succeeded
```

### 6.3. Batch bridge и RPC

Текущий bridge реален, но batch-oriented: для каждого tactic prefix создаётся и проверяется Lean
source. Это медленнее постоянного RPC процесса, зато работает через уже существующий
`LeanProofChecker` protocol и не зависит от конкретной версии Lean server API.

Архитектурная стена «нет реальных Lean states» пробита: PUCT получает состояния и переходы от
Lean, а не от строкового `_apply_tactic`. Следующая оптимизация — persistent Lean worker/LeanDojo
adapter под тот же `LeanTacticDriver` protocol; она не требует переделки DAG, PUCT, critic,
retrieval или formal gate.

## 7. Personal Mathlib в Lean search

Только записи с реальным Lean acceptance и сохранённым Lean source превращаются в действия:

```text
exact <lemma_name>
apply <lemma_name>
```

SYMBOLIC-записи не подставляются в Lean как якобы формальные theorem declarations. Они остаются
доступными для symbolic environments через certificate replay.

## 8. CLI

### Обычный proof search с lemma retrieval, stress testing и schemas

```powershell
math-research-agent `
  "Prove that n^3 - n is divisible by 6 for every integer n." `
  --proof-search-mode hierarchical-dual `
  --proof-search-lemma-invention `
  --personal-mathlib ".\state\personal_mathlib.sqlite" `
  --proof-search-iterations 128 `
  --proof-search-timeout 30 `
  --profile
```

Все три v0.10 слоя включены по умолчанию при наличии PersonalMathlib. Для ablation доступны:

```text
--no-proof-search-lemma-retrieval
--no-proof-search-lemma-stress
--no-proof-search-schema-guidance
```

### Mining schemas

```powershell
math-research-mine-schemas `
  ".\state\personal_mathlib.sqlite" `
  --min-occurrences 3 `
  --min-distinct-problems 3 `
  --output ".\state\proof_schemas.json"
```

### Обучение Lean critic

```powershell
math-research-train-lean-critic `
  ".\audit\lean_attempts.jsonl" `
  --output ".\models\lean_critic.json" `
  --dimensions 512 `
  --hidden-units 32 `
  --epochs 20
```

### Отдельный Lean tactic search

```powershell
math-research-lean-search `
  "Prove that n - n is divisible by 1 for every integer n." `
  --lean-command "lake env lean" `
  --lean-project-dir ".\lean_project" `
  --iterations 128 `
  --timeout 120 `
  --personal-mathlib ".\state\personal_mathlib.sqlite" `
  --lean-critic-model ".\models\lean_critic.json"
```

### Полный агент с Lean tactic search как formal prover

```powershell
math-research-agent `
  "Prove that n - n is divisible by 1 for every integer n." `
  --lean-proof-search `
  --lean-command "lake env lean" `
  --lean-project-dir ".\lean_project" `
  --lean-search-tactic "intro n" `
  --lean-search-tactic "omega" `
  --lean-search-iterations 128 `
  --lean-critic-model ".\models\lean_critic.json" `
  --personal-mathlib ".\state\personal_mathlib.sqlite"
```

Benchmark CLI поддерживает те же proof-search ablations и `--lean-proof-search`.

## 9. Честная граница

v0.10 предоставляет реальный универсальный Lean tactic-state boundary, но качество поиска всё
ещё зависит от:

- доступного набора тактик;
- способности translator формализовать постановку;
- импортов Mathlib;
- наличия Lean/Mathlib runtime;
- generated/retrieved tactic candidates;
- доменного покрытия symbolic adapters.

Геометрия, комбинаторика, неравенства и функциональные уравнения не становятся автоматически
решёнными от наличия общего PUCT. Для них нужны формализация, domain-specific actions и datasets.
Однако теперь эти домены можно добавлять как новые `ProofSearchEnvironment` или формализовать в
Lean и исследовать через общий tactic-state bridge, не имитируя переходы строками.
