# Math Research Agent v0.11.2 — исправление архитектурных профилей и IMO-телеметрии

## Корневая причина canary-результата

Canary не доказывал, что DeepSeek «решил 3 из 3». Manifest помечал задачи как
`evaluation_mode=telemetry_only`, `expected_level=UNCHECKED`, а старый runner автоматически считал
`UNCHECKED >= UNCHECKED` успешным прохождением. Одновременно benchmark CLI включал proof search,
но оставлял выключенными iterative refinement, strategy memory, negative knowledge, verification
cascade, swarm и audit. Эти подсистемы управлялись разрозненными environment flags и не имели
одного согласованного режима запуска.

Кроме того, старый benchmark JSON сохранял только агрегаты. Он отбрасывал полный `FinalReport`,
поэтому по нему нельзя было проверить математическое содержание финального ответа, выбранные
гипотезы, причины `UNCHECKED` и конкретные ошибки verifier.

## Исправление

Добавлены три согласованных профиля:

- `legacy` — прежнее консервативное поведение;
- `research` — полный single-agent research loop;
- `maximal` — `research` плюс hypothesis swarm.

`math-research-benchmark` теперь по умолчанию использует `research`. Профиль включает:

- iterative refinement;
- strategy memory;
- negative knowledge;
- hierarchical-dual proof search;
- lemma invention, retrieval, stress testing и schema guidance;
- PersonalMathlib;
- verification cascade;
- hash-chain audit.

Формальный уровень по-прежнему не включается автоматически: для него нужен реальный Lean.

В отчёт добавлены `active_architecture_components`, `profile_integrity` и список отсутствующих
компонентов. Телеметрические задачи больше не участвуют в pass rate. В JSON сохраняется полный
структурированный отчёт каждой попытки, а рядом создаются отдельные Markdown-файлы по задачам.

## DeepSeek reasoning effort

Добавлен opt-in параметр:

```powershell
--deepseek-reasoning-effort max
```

Он передаётся только когда указан явно. Default request shape не изменён. Использовать параметр
следует только если выбранный endpoint и model ID действительно его поддерживают.

## Рекомендуемый IMO canary

```powershell
math-research-benchmark `
  ".\benchmarks\imo_canary_3.jsonl" `
  --name "imo-canary-3-v0112-max" `
  --architecture-profile maximal `
  --state-dir ".\state\imo_canary_v0112" `
  --attempts 1 `
  --llm-provider deepseek `
  --deepseek-model "$env:DEEPSEEK_MODEL" `
  --deepseek-base-url "$env:DEEPSEEK_BASE_URL" `
  --deepseek-temperature none `
  --deepseek-max-tokens 16384 `
  --deepseek-json-mode prompt-only `
  --deepseek-thinking-mode model-default `
  --deepseek-reasoning-effort max `
  --deepseek-timeout 900 `
  --deepseek-max-retries 0 `
  --deepseek-max-concurrent 3 `
  --deepseek-max-api-requests 120 `
  --proof-search-iterations 256 `
  --proof-search-timeout 120 `
  --max-run-seconds 900 `
  --json ".\results\imo_canary_3_v0112_max.json" `
  --markdown ".\results\imo_canary_3_v0112_max.md" `
  --case-report-dir ".\results\imo_canary_3_v0112_max_cases"
```

Этот запуск измеряет реальную работу архитектуры. Но задачи остаются telemetry-only, поэтому он
показывает наблюдаемый уровень верификации и качество отчётов, а не формальную accuracy.
