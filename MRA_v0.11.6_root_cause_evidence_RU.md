# Доказательная карта первопричины v0.11.6

## 1. Наблюдаемое противоречие

В live-отчёте v0.11.5 функциональные кандидаты содержали явные формулы, например константы,
аффинные и кубические семейства. Admission поставил им `candidate_executable=true`. Позже verifier
для пяти из них создал `candidate_validation: failed` с причиной `No explicit function family was
parsed`.

Это логическое противоречие внутри системы:

```text
Executable(candidate) = true
и одновременно
ParseForExecution(candidate) = failure
```

Оно невозможно при едином типизированном контракте и возможно только при нескольких независимых
интерпретациях одного свободного текста.

## 2. Почему первый симптом не был принят за корень

Проверялись альтернативные объяснения:

### Гипотеза A: недостаточный regex

Расширение regex позволило бы разобрать конкретные строки `2x+C`, но не устранило бы повторный parsing.
Следующая непривычная запись снова могла бы пройти admission и упасть при execution. Гипотеза
объясняла один вход, но не архитектурное противоречие.

### Гипотеза B: semantic dedup недостаточно силён

Dedup уже схлопывал эквивалентные `{3}`, но functional candidates были математически различны.
Схлопывать constants, affine и cubic candidates было бы ошибкой. Проблемой было не количество
разных кандидатов, а отсутствие согласованного executable object.

### Гипотеза C: ExperimentRunner должен просто игнорировать parse failure

Это скрывало бы неисполняемый кандидат и могло бы повысить его без evidence. Fail-open несовместим с
девизом проекта.

### Подтверждённый корень

Управляющим объектом оставался свободный текст. Admission, identity и execution не делили одну
типизированную trust boundary. Корень подтверждается тем, что новая архитектура делает состояние
`executable but unparseable later` недостижимым: parsing происходит до admission, downstream получает
готовый объект, а digest контролирует неизменность.

## 3. Исправление, которое опровергает старый failure mode

### Инварианты

Для synthesis candidate теперь действуют инварианты:

```text
candidate_executable = true
⇒ typed_candidate существует
⇒ typed_candidate прошёл schema + semantic validation
⇒ source_digest совпадает
⇒ identity и verifier используют тот же typed_candidate
```

Нарушение digest:

```text
typed_candidate_integrity_error
→ candidate_executable = false
→ один candidate_validation failure
→ никакого downstream routing
```

### Конструктивные тесты

1. Три формы из live-отчёта успешно admitted как `FUNCTION_FAMILY_SET`.
2. Переменные и параметры переименовываются без изменения semantic identity.
3. Ограничения параметров меняют identity.
4. Мутация `candidate_answer` после admission не приводит к reparse.
5. False quadratic candidate получает deterministic counterexample и не запускает второй tool.
6. Cubic candidate выигрывает не по prose score, а по максимальному покрытию obligations.
7. Refuted candidate не попадает в final answer, но его counterexample остаётся в отчёте.

## 4. Дополнительный поиск латентных первопричин

После основного исправления был проведён поиск соседних мест, где LLM-текст мог становиться policy.
Обнаружены и закрыты следующие классы дефектов.

### 4.1. LLM-интерпретация side conditions

LLM мог записать в assumptions, что «linear» означает `ax`. Это не доказательство авторской
конвенции. Теперь неоднозначность фиксируется, а side-condition certificate не выдаётся до её
разрешения.

### 4.2. LLM-добавленные обязательства

LLM мог добавить произвольное proof obligation, для которого нет verifier adapter, и тем самым
создать вечный незакрываемый gate. Обязательные obligations теперь принадлежат deterministic
`ResearchContract`; extras — только provenance.

### 4.3. Adapter poisoning

LLM `structured_data` мог назвать executable adapter. Теперь adapter выбирается из исходной задачи;
исключение разрешено только доверенному deterministic synthesizer.

### 4.4. Параметрическое вырождение

Generic degree не гарантирует, что все члены семейства нелинейны. Введён symbolic degeneracy check с
учётом constraints.

### 4.5. Неустойчивая semantic identity

Простая сортировка имён параметров не гарантировала alpha-equivalence для нескольких параметров.
Канонизация перебирает малое множество переименований и выбирает единую совместную форму выражений и
ограничений.

### 4.6. Тихая потеря альтернатив

Свободный текст мог содержать несколько семейств в неподдерживаемом разделителе, а parser — взять
только первое. Теперь непомеченные/неразобранные alternatives вызывают fail-closed parse error.

### 4.7. Unsupported-family revision loop

Валидный typed candidate без совместимого adapter мог считаться «есть ещё работа» и запускать LLM
revision. Теперь это отдельное терминальное состояние `unsupported_claim_family`.

### 4.8. Неверное ранжирование частичных ответов

Проза, число evidence records или общий score могли поставить слабый кандидат выше кандидата,
закрывшего больше obligations. Введено obligation-aware ranking; частичные candidates не получают
`SUPPORTED` автоматически.

### 4.9. Глобальный reasoning effort для всех стадий

High/max полезен для доказательного reasoning, но не обязательно для короткого structured swarm
answer. Один глобальный режим создавал систематический JSON token exhaustion. Введена независимая
stage-local policy с default `medium` для swarm.

## 5. Негативные гарантии

Система теперь намеренно не делает следующее:

- не использует `str(response)` как ответ модели;
- не принимает reasoning prose без exact-schema validation;
- не превращает LLM assumptions/constraints в verifier policy;
- не reparses изменённый answer text после admission;
- не кэширует failed/unsupported как evidence;
- не смешивает candidates разных problem fingerprints;
- не объявляет ambiguous side condition доказанным;
- не выдаёт полноту по bounded search.

## 6. Результат offline canary

Детерминированный canary без API сохранил математические уровни и сократил execution до одного
жизненного цикла на кандидат:

```text
floor-sum:            SAMPLED_TESTS / supported / 2 tool calls
permutation minimum:  SAMPLED_TESTS / supported / 2 tool calls
functional equation:  SYMBOLIC / unresolved / 2 tool calls
API requests:         0
```

В функциональном отчёте cubics имеют проверенные `candidate_satisfaction` и `side_conditions`, а
непроверенным остаётся только `candidate_completeness`. Неоднозначность слова `linear` выводится в
side-condition contract, а не скрывается.

## 7. Что ещё нельзя считать доказанным

- Нет live-измерения, насколько default swarm `medium` уменьшает token exhaustion именно на
  DeepSeek V4 Pro; для этого нужен один ограниченный probe.
- Нет общего prover adapter для произвольных functional equations/classification problems.
- Нет completeness proofs для трёх canary-задач.
- Реальный Lean gate не запускался.

Эти ограничения не замаскированы: неподдерживаемые typed families завершаются явным
`unsupported_claim_family`, а неполные ответы остаются `unresolved` или на bounded evidence level.
