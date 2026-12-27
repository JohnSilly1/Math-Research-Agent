# Math Research Agent v0.11.5 — семантическая идентичность и исполняемый фронтир

## Что было доказано на live-probe v0.11.4

В одном запуске один и тот же математический ответ появился как `{3}`, `N = 3`, `3` и в
нескольких длинных формулировках. Система считала их разными гипотезами, а затем повторила для
них одинаковые `candidate_falsification` и `candidate_symbolic_check`. Прогон завершился только
после `duplicate_revision`.

Отдельно live-телеметрия установила причину одного fallback-вызова DeepSeek: ответ не был пустым,
но завершился с `finish_reason='length'` и `token_exhausted=true`. Значит в этом вызове модель не
успела закрыть JSON-контракт, а не потеряла готовый ответ между `content` и
`reasoning_content`.

## Установленная первопричина

Проблемой был не один слабый regex и не просто отсутствие кэша. В системе отсутствовал единый
идентификатор **математического объекта исследования**:

```text
LLM-формулировка
→ Hypothesis как единица идентичности
→ evidence принадлежит конкретной формулировке
→ новая формулировка считается новым прогрессом
→ одинаковые инструменты запускаются повторно
```

Три слоя использовали разные текстовые fingerprint:

1. генератор гипотез;
2. swarm-дедупликация;
3. iterative revision.

Поэтому локальный патч в одном из слоёв не устранял бы причину.

## Исправление

### 1. Typed semantic candidate identity

Добавлен `research/candidate_identity.py`. Для synthesis-задач ключ строится по типу задачи и
канонической структуре ответа:

- `find_all` / `classify`: нормализованное множество целых;
- `optimize_min` / `optimize_max`: каноническая SymPy-формула;
- `functional_equation`: отсортированные канонические семейства с нормализацией имён параметров;
- неизвестные формы: консервативный structured/text fallback.

Эквивалентные `{3}`, `N=3`, `3`, `only N=3` имеют один ключ. Разные `{3}` и `{3,7}` — разные
ключи. Альтернативные proof routes, claims, witnesses и provenance не выбрасываются, а
прикрепляются к одному кандидату.

Один и тот же механизм применяется в HypothesisEngine, HypothesisSwarm и revision loop.

### 2. Semantic evidence ownership

Детерминированное evidence теперь адресуется через:

```text
problem identity + semantic candidate identity + typed request
```

Повторная словесная формулировка получает ссылку на исходный experiment и не вызывает инструмент
повторно. Кэш живёт только внутри одного TaskState; ошибки и пропуски не используются как
положительное evidence; formal proof не кэшируется этим механизмом.

### 3. Executable frontier вместо «новый текст = прогресс»

После каждой итерации система проверяет:

- кандидат исполняемый;
- есть положительное evidence;
- нет failed/error/counterexample результата;
- все совместимые typed actions уже выполнены.

Если новых исполняемых действий нет, LLM не вызывается только ради новой формулировки. Прогон
останавливается с `evidence_frontier_saturated`, не меняя epistemic verdict: недоказанная полнота
остаётся недоказанной.

### 4. Безопасное восстановление token-truncated batch

При `finish_reason=length` повторный дорогой запрос автоматически не делается. Для схемы с одним
полем-списком Pydantic-моделей провайдер может извлечь только полностью закрытые JSON-объекты,
проверить каждый элемент по точной схеме и заново валидировать внешний batch.

Источник помечается как:

```text
content_truncated_batch_validated
```

Незакрытый первый объект, prose или schema-invalid объект отклоняются fail-closed.

### 5. Корректная привязка provider telemetry к swarm agent

Во время аудита найден ещё один корневой дефект диагностики. Thread id swarm-worker не совпадает с
thread id синхронного SDK-вызова, потому что DeepSeek provider использует `asyncio.to_thread`.
Сопоставление по thread id могло оставлять успешные вызовы без provenance.

Добавлен логический `ContextVar` call id. Он переносится через async/thread boundary и сохраняется
в `DeepSeekCallRecord.context_id`. Каждый `SwarmAgentRun` получает только свои diagnostics без
угадывания.

### 6. Два подтверждённых Windows boundary-дефекта

- JSON-over-stdio для local formal prover принудительно использует UTF-8, а не системную cp1251.
- benchmark JSONL читается как `utf-8-sig`, поэтому PowerShell BOM не ломает первую строку.

## Контролируемое сравнение v0.11.4 → v0.11.5

Одинаковый fake-LLM возвращал три синтаксических варианта одного ответа.

### Без swarm

| Метрика | v0.11.4 | v0.11.5 |
|---|---:|---:|
| Семантические кандидаты в состоянии | 3 | 1 |
| Реальные tool executions | 6 | 2 |
| Provider calls | 4 | 3 |
| Stop reason | `duplicate_revision` | `evidence_frontier_saturated` |

### Со swarm

| Метрика | v0.11.4 | v0.11.5 |
|---|---:|---:|
| Swarm generated | 3 | 3 |
| Swarm candidates after dedup | 3 | 1 |
| Гипотезы к концу | 4 | 1 |
| Реальные tool executions | 8 | 2 |
| Provider calls | 7 | 5 |
| Stop reason | `duplicate_revision` | `evidence_frontier_saturated` |

Сокращение tool executions на этом reproducer: 75%. Сокращение provider calls: 2 из 7. Это не
обещание такого же процента токенов на любом live-запуске: три начальных swarm-роли всё ещё
являются тремя оплачиваемыми запросами. Исправление убирает доказанную повторную работу после их
возврата, но не притворяется, что стоимость независимого поиска исчезла.

## Проверка сборки

- `pytest`: 192 passed, 4 external tests skipped;
- `compileall`: passed;
- controlled before/after non-swarm and swarm reproducers: passed;
- deterministic IMO canary-3: уровни `2 / 2 / 4`, API requests `0`;
- wheel build and archive integrity: выполняются перед упаковкой;
- live DeepSeek и real Lean в сборке v0.11.5 не вызываются;
- Ruff недоступен в среде сборки.
