# Полевые испытания v0.11

## Цель первого дня

Не пытайтесь сразу измерять «решает ли агент IMO». Сначала подтвердите четыре независимых контура:

1. provider transport стабилен на одной structured задаче;
2. deterministic proof/refutation даёт корректные сертификаты;
3. PersonalMathlib действительно сокращает повторный поиск;
4. benchmark сохраняет результаты и не скрывает fallback.

## 0. Установка

```powershell
Expand-Archive .\math_research_agent_v0.11.0_frontier_open_research.zip -DestinationPath .
cd .\math_research_agent_v0.11.0_frontier_open_research
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[api,dev]"
python -m pytest -q
```

Ожидаемый offline result сборки: `158 passed, 4 skipped`.

## 1. Детерминированный контроль

```powershell
math-research-agent `
  "Prove that n^3 - n is divisible by 6 for every integer n." `
  --proof-search-mode hierarchical-dual `
  --proof-search-lemma-invention `
  --personal-mathlib .\state\personal_mathlib.sqlite `
  --proof-search-iterations 128 `
  --proof-search-timeout 30 `
  --profile
```

Проверьте:

- итог не ниже `SYMBOLIC`;
- нет LLM tokens при отключённом provider;
- `personal_mathlib.sqlite` создан;
- terminal certificate содержит полную residue evidence.

## 2. Повтор с alpha-renaming

```powershell
math-research-agent `
  "Prove that k^3 - k is divisible by 6 for every integer k." `
  --proof-search `
  --personal-mathlib .\state\personal_mathlib.sqlite `
  --proof-search-iterations 64 `
  --profile
```

В proof path ожидается `invoke_lemma`. Сертификат должен быть пересобран для `k`, а не скопирован
как строка про `n`.

## 3. Frontier pressure

Сначала убедитесь, что родительская лемма о делимости на 2 лежит в PersonalMathlib. Затем:

```powershell
math-research-frontier `
  --personal-mathlib .\state\personal_mathlib.sqlite `
  --statement "n^3 - n is divisible by 2 for every integer n" `
  --direction strengthen_conclusion `
  --max-candidates 5 `
  --output .\results\frontier.json
```

Ожидаемая качественная картина:

- некоторые multiples refuted конкретным residue witness;
- делимость на 6 independently proved и admitted;
- ни один `SURVIVED_NOT_PROVED` не попадает в библиотеку как theorem.

## 4. Open-problem workspace

Для smoke используйте решаемую задачу, чтобы проверить механику persistence:

```powershell
math-research-open-problem --workspace .\state\open.sqlite init `
  --id divisibility-demo `
  --title "Open research workflow smoke" `
  --statement "n^3 - n is divisible by 6 for every integer n" `
  --domain number_theory

math-research-open-problem --workspace .\state\open.sqlite run `
  --problem-id divisibility-demo `
  --max-actions 4 `
  --action-type attempt_refutation `
  --action-type attempt_proof `
  --iterations 128 `
  --timeout 30

math-research-open-problem --workspace .\state\open.sqlite status `
  --problem-id divisibility-demo
```

После этого переходите к реальному исследовательскому workspace. Для неподдерживаемого claim root
должен оставаться OPEN с `proof_adapter_unsupported=true`, а не исчезать из frontier.

## 5. Hosted LLM

Начните с одного вызова и `max_concurrent=1`. Для agent pipeline используйте request pacing на
уровне provider, а не только semaphore. При 429 остановите цикл; не продолжайте генерировать
десятки fallback-вызовов.

Для cross-domain analogy сначала наполните локальный literature store, затем:

```powershell
math-research-analogies `
  "<задача>" `
  --literature-store .\state\literature.sqlite `
  --domain number_theory `
  --top-k 5 `
  --stress-test `
  --llm-provider <provider> `
  <provider flags> `
  --output .\results\analogies.json
```

Смотрите не на красоту объяснения, а на:

- foreign-domain exclusion;
- наличие explicit structural correspondence;
- наличие falsification tests;
- parseable generated hypothesis;
- independent stress result.

## 6. Реальный Lean

```powershell
math-research-lean-search `
  "Prove that n - n is divisible by 1 for every integer n." `
  --lean-command "lake env lean" `
  --lean-project-dir .\lean_project `
  --lean-cache .\state\lean_cache.sqlite `
  --iterations 128 `
  --timeout 120 `
  --json .\results\lean_search.json
```

Повторите команду. Во втором отчёте `lean_cache.hits` должен увеличиться. Это проверяет resume и
transposition reuse, но final FORMAL всё равно требует exact placeholder-free acceptance.

## 7. IMO pilot

Проводите в три прохода:

1. deterministic/hierarchical-dual без LLM;
2. один ResearchBundle/linear LLM path без swarm;
3. bounded swarm только после стабильных одиночных запросов.

Для каждой задачи сохраняйте:

- provider/model;
- actual API requests;
- tokens;
- rate-limit/timeouts;
- deterministic fallback count;
- verification level;
- formal acceptance;
- wall time;
- PersonalMathlib reads/writes;
- proof-search nodes/edges/iterations.

Не используйте `Short Answer` dataset как proof benchmark, пока не подключён отдельный answer
evaluator. Такой прогон измеряет stress/telemetry/verification coverage, а не честную IMO accuracy.

## Stop conditions

Остановите массовый прогон, если:

- подряд 3 provider 429/5xx;
- один case превысил whole-case budget;
- JSON/token telemetry остаётся нулевой при успешном LLM response;
- checkpoint не обновляется после задачи;
- FORMAL появился без exact Lean source и checker digest.

## Дополнение v0.11.2: профили и честная telemetry-only оценка

Для IMO canary используйте `--architecture-profile research` или `maximal`. Benchmark CLI теперь
по умолчанию выбирает `research`; в итоговом JSON проверяйте:

```text
run_configuration.profile_integrity = true
run_configuration.active_architecture_components
```

`maximal` добавляет swarm и повышает стоимость API. `research` оставляет swarm выключенным, но
включает iterative refinement, обе памяти, verification cascade, proof search, PersonalMathlib и
audit.

Manifest `imo_canary_3.jsonl` является telemetry-only. Поэтому `passed` и `success_at_k` должны быть
`null`, а не `true`. Оценивать нужно `observed_level`, `observed_verdict`, полный `agent_report` и
отдельные Markdown-файлы в `--case-report-dir`.

Для endpoint, который документирует уровни reasoning effort:

```powershell
--deepseek-reasoning-effort max
```

Параметр является явным passthrough и по умолчанию не отправляется.
