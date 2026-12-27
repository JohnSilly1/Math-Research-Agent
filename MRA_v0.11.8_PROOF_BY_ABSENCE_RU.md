# Доказательная карта Math Research Agent v0.11.8

## Проверяемая гипотеза о корне архитектурной проблемы

### Наблюдение

После v0.11.7 кандидаты стали типизированными, но completeness оставалась внешней обязанностью.
Предложение добавить отдельный pipeline для каждого класса задач создало бы несколько независимых
семантик доказательства, повторное разбирательство текста и разные правила confidence.

### Корневая причина

В архитектуре отсутствовал единый объект для поиска пустоты complement:

```text
typed candidate
+ original constraints
+ required completeness obligations
+ verified consequences
+ adversarial obligations
+ exact closure certificate
```

Без него каждая предметная область должна была бы заново изобретать полноту.

### Конструктивная проверка

Добавлен один `ProofByAbsenceEngine`, который принимает `ProblemSpec`, `Hypothesis` и
`TypedCandidate`, независимо от предметной области. Его результат всегда представлен одной схемой
`ProofByAbsenceSummary` и одним `proof_by_absence` experiment.

## Инварианты доверия

1. **Candidate integrity** — только прошедший typed trust boundary кандидат.
2. **Source semantics** — неоднозначные соглашения задаются benchmark/source conventions, не LLM.
3. **Tool verification** — LLM может предложить атаку, но не может закрыть её голосованием.
4. **Exact scope** — completeness требует domain-exhaustive/complement-empty certificate.
5. **ProofDAG integrity** — terminal зависит только от существующих проверенных узлов.
6. **No confidence laundering** — partial PBAE не даёт obligation evidence.
7. **Failure visibility** — каждый miner operator и LLM debate оставляют structured diagnostics.
8. **Bounded execution** — caps SymPy, compute budget, provider request cap и stage-local timeout.

## Что доказано тестами

### Положительный exact closure

Для конечной классификации `n^2=1` над целыми SymPy `solveset` выдаёт exact set `{-1,1}`.
Канонический candidate совпадает с ним. PBAE:

- создаёт exact solution invariant;
- открывает пять adversarial obligations;
- разрешает их exact complement certificate;
- строит terminal `PROVED` в ProofDAG;
- закрывает `candidate_necessity` и `candidate_completeness` на SYMBOLIC.

### Отрицательные тесты

PBAE не закрывает полноту, когда:

- есть только sampled evidence;
- symbolic label не имеет universal scope;
- experiment завершился ERROR;
- `claim_support=false`;
- кандидат имеет валидированный counterexample;
- граф содержит цикл или dangling dependency;
- пять атак отработали без exact partition;
- функциональное residual равно нулю только для перечисленных семейств, но классификация всех
  функций отсутствует.

### Безопасность

Тест с Python payload внутри исходной формулы не создаёт файл. Unrelated floor не сертифицирует
интегральность другой стороны равенства. Constraint graph не переподключает неизвестную зависимость
к корню. LLM provider failure оставляет пять heuristic attacks и audit error.

## Результат на трёх IMO canary

| Задача | Найденные общие инварианты | Closure |
|---|---|---|
| Floor-sum | candidate complement; `N mod 4 in {3}` | partial |
| Перестановки | candidate complement; bijection product; floor layer-cake | partial |
| Functional equation | exact substitutions; difference elimination; typed-family residuals | partial |

Ни одна из трёх задач не получила ложного повышения полноты. Это важнее искусственного зелёного
benchmark: движок подтвердил архитектурную способность искать отсутствие, но честно показал, что
имеющихся generic operators пока недостаточно для universal closure этих задач.

## Заранее закрытые будущие failure modes

- exact closure теперь строится после self-debate, а не до него;
- closure dependencies проверяются и топологически сортируются;
- LLM debate не вызывается после готового exact certificate;
- provider timeout ограничивается stage policy и не может быть увеличен;
- интегральность связана с конкретной стороной target equality;
- существующий exact evidence фильтруется по status, level, claim support и counterexamples;
- один miner exception не уничтожает остальные результаты;
- audit различает LLM attempt, успешный request и provider error.

## Ограничения, которые остаются открытыми

- нет общего алгоритма, гарантирующего нахождение полезного инварианта для любой задачи;
- SymPy timeout для отдельной CPU-операции является cooperative после ограничений сложности, а не
  принудительным убийством процесса;
- конечный self-debate не может перечислить все логически возможные атаки;
- formal closure требует реально принятого Lean proof;
- функциональные уравнения без регулярности требуют дискретных/алгебраических выводов, а не
  производных.

Эти ограничения отражаются в отчёте как открытые obligations, а не маскируются confidence.
