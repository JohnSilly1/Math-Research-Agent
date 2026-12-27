# Math Research Agent v0.9.0

## Dual MCTS, иерархические sketches, изобретение лемм и проверяемое самообучение

Версия 0.9.0 развивает фундамент `ProofDAG + PUCT` из v0.8 в систему, где поиск
доказательства, поиск опровержения, планирование подцелей, накопление проверенных лемм и
формирование curriculum связаны одним принципом:

> Никакой план, эвристика, LLM-ответ или обученная сеть не повышает уровень доказательности.
> Уровень меняется только после независимого проверяемого сертификата.

## 1. Что было изменено относительно исходного наброска

Исходные идеи были сильными, но буквальная реализация создавала несколько рисков.

### Не используется одна физическая transposition table для `P` и `¬P`

Proof-state и refutation-state имеют разную семантику и разные допустимые действия. Их
безусловное объединение по строковому ключу может ошибочно склеить состояния. Вместо этого
реализованы:

- отдельный `ProofDAG` для каждой стороны;
- общий `SharedProofKnowledge`;
- обмен только проверенными сертификатами;
- явная привязка контрпримера к claim или lemma key.

Это сохраняет преимущества CEGIS, не смешивая несовместимые пространства состояний.

### Dual search чередуется детерминированно

Две стороны не мутируют общий граф из разных потоков. Координатор выполняет ограниченное
число `step()` proof-сессии, публикует сертификаты, затем выполняет `step()` refutation-сессии.
Так:

- нет гонок;
- повторяемость зависит только от seed и окружений;
- refutation получает ход даже если proof разрешился очень быстро;
- конфликт «proof certificate + counterexample certificate» обнаруживается и переводит run в
  `ERROR`, а не скрывается выбором одной стороны.

## 2. Stateful PUCT

`ProofSearchSession` хранит DAG и статистику между итерациями.

Один вызов `step()` выполняет:

1. selection по edge-local PUCT;
2. expansion листа;
3. проверяемые transitions среды;
4. evaluation, если terminal outcome не получен;
5. backpropagation только по выбранному пути;
6. возврат `SearchStep` со списком новых рёбер.

`ProofMCTS.search()` сохранён как совместимая обёртка для старого all-at-once режима.

Жёсткие лимиты:

- iterations;
- nodes;
- edges;
- depth;
- actions per node;
- wall-clock timeout.

## 3. Dual proof/refutation search

`DualProofSearch` запускает две `ProofSearchSession`:

```text
Proof environment ─┐
                   ├─ SharedProofKnowledge ─ certificate exchange
Refutation env. ───┘
```

### Разрешённые типы обмена

#### Проверенный контрпример

Сертификат должен содержать:

- `target_key`;
- `target_kind` (`claim` или `lemma`);
- concrete assignment;
- witness data;
- verifier identity;
- `verified=True` на edge.

Контрпример к лемме вызывает `ProofDAG.kill_by_lemma()`. Отсекаются только узлы, где
`depends_on_lemmas` явно содержит соответствующий canonical key.

#### Проверенное необходимое условие

Proof tree может опубликовать одно или несколько necessary conditions. Например, из

```text
m | P(n)
```

и разложения `m` на prime powers выводятся необходимые условия делимости на каждый prime
power. Refutation environment использует их только для приоритизации residue witnesses.
Условие не является доказательством и не создаёт verdict.

### Почему refutation exhaustion не доказывает claim автоматически

Если refutation tree не нашёл контрпример, он завершает ветвь как `DEAD_END`. Доказательство
всё равно должно прийти от proof environment. Отсутствие найденного свидетеля не подменяет
универсальный аргумент.

## 4. Abductive lemma invention

`AbductiveLemmaGenerator` строит bridge lemmas между текущим состоянием и целью.

Источники кандидатов:

- deterministic domain heuristics;
- optional structured LLM response.

Каждый кандидат получает:

- statement;
- rationale;
- suggested dependencies;
- origin metadata.

Затем candidate resolver строит отдельное проверяемое environment. Лемма допускается в
sketch только если отдельный search вернул `PROVED` и terminal certificate прошёл среду.

Текущие concrete lemma classes:

- prime-power divisibility bridge;
- exact polynomial identity;
- target composition lemma.

LLM не может сам присвоить `admitted=True`.

## 5. Hierarchical proof sketching

`ProofSketch` — типизированный DAG подцелей.

Для каждой `SketchSubgoal` задаются:

- стабильный id;
- statement;
- dependencies;
- required/optional;
- invented flag;
- kind;
- metadata.

Pydantic validator проверяет:

- уникальность id;
- существование зависимостей;
- отсутствие self-dependency;
- наличие final subgoal;
- ацикличность через topological sort.

### Выполнение

1. Генератор строит sketch.
2. Подцели сортируются топологически.
3. Для каждой подцели resolver создаёт verified environment.
4. Подцель решается single или dual search.
5. Required failure останавливает sketch.
6. Optional failure сохраняется, но не разрушает доказательство.
7. При разрешённом revision budget sketch generator получает точную причину failure.
8. Финальная composition subgoal проверяет сертификаты зависимостей.

### Детерминированный divisibility sketch

Для модуля `m` строятся подцели по prime powers. Для `m=6`:

```text
P(n) divisible by 2 ─┐
                     ├─ LCM composition ─> P(n) divisible by 6
P(n) divisible by 3 ─┘
```

Composition environment не доверяет строкам. Оно проверяет:

- что dependency certificates относятся к одному выражению и переменной;
- что каждый modulus соответствует dependency;
- что LCM dependency moduli кратен target modulus;
- что каждый residue certificate самостоятельно корректен.

## 6. Personal Mathlib

`PersonalMathlib` — SQLite-хранилище двух разных типов знания.

### SYMBOLIC lemma

При записи сертификат математически пересчитывается:

- residue evidence должно содержать ровно все классы;
- значения выражения вычисляются заново;
- остатки вычисляются заново;
- polynomial identity нормализуется заново;
- composition рекурсивно перепроверяет dependencies и LCM.

Метке `method` недостаточно.

### FORMAL lemma

Для FORMAL требуются:

- accepted Lean checker result;
- return code 0;
- Lean source;
- SHA-256 исходника, совпадающий с checker result;
- безопасный Lean identifier.

Только FORMAL records экспортируются в `.lean` module. SYMBOLIC records не маскируются под
Lean-теоремы.

## 7. Proof compression

`ProofCompressor` выполняет две разные операции.

### Terminal lemma extraction

Теорема сохраняется только из terminal `PROVED` result с допустимым повторно проверенным
сертификатом.

### Macro mining

Из повторяющихся verified traces извлекаются action subsequences:

```text
factor_expression → decompose_modulus → residue_exhaustion
```

Это search macros, а не математические теоремы. Macro может повысить prior будущей policy,
но не является evidence.

## 8. Reflective curriculum

`ReflectiveCurriculum` не решает одну задачу дважды с разными бюджетами. Один run получает
достаточный hard cap, после чего классифицируется по фактической сложности.

Disposition:

- `TOO_EASY`: разрешено раньше нижней границы;
- `ACCEPTED`: разрешено внутри frontier band;
- `DEFERRED`: не разрешено или вышло за верхнюю границу;
- `INVALID`: генератор создал неподдерживаемую/некорректную задачу;
- `DUPLICATE`: canonical problem key уже встречался.

Curriculum item хранит:

- statement;
- outcome;
- iterations;
- nodes/edges;
- dead branches;
- invented lemma count;
- novelty score;
- полный verified trace.

Для измеримой сложности используется incremental divisibility environment: один search step
проверяет один новый residue class. Поэтому число итераций связано с реальным объёмом
проверки, а не с искусственным sleep.

## 9. CLI

### Полный hierarchical-dual run

```powershell
math-research-agent `
  "Prove that n^3 - n is divisible by 6 for every integer n." `
  --proof-search-mode hierarchical-dual `
  --proof-search-lemma-invention `
  --proof-search-iterations 128 `
  --proof-search-timeout 30 `
  --proof-search-max-modulus 128 `
  --personal-mathlib ".\\state\\personal_mathlib.sqlite" `
  --profile
```

### Curriculum

```powershell
math-research-curriculum `
  --episodes 1000 `
  --seed 0 `
  --min-iterations 8 `
  --max-iterations 128 `
  --search-budget 512 `
  --output ".\\datasets\\curriculum.jsonl"
```

### Compression

```powershell
math-research-compress-proofs `
  ".\\state\\personal_mathlib.sqlite" `
  --min-occurrences 3 `
  --min-steps 2 `
  --max-steps 6 `
  --output ".\\state\\proof_macros.json"
```

## 10. Честная граница v0.9

Общие инфраструктурные части уже не привязаны к делимости:

- stateful PUCT;
- transposition-aware DAG;
- dual coordinator;
- shared certificate knowledge;
- hierarchical sketch DAG;
- lemma admission protocol;
- personal library;
- curriculum pipeline.

Но конкретные verified environments пока покрывают:

- univariate integer polynomial divisibility;
- exact univariate polynomial identities;
- deterministic divisibility certificate composition.

Для произвольных IMO-задач нужен следующий concrete adapter:

```text
Lean RPC / LeanDojo-style bridge
  → настоящий Lean proof state
  → legal tactic application через Lean
  → child goals от Lean
  → verified terminal state от kernel
```

До появления такого адаптера LLM может планировать общую задачу, но generic tactic search по
произвольным строкам намеренно не выдаётся за формальный theorem proving.
