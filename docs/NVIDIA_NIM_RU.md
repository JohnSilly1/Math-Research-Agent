# NVIDIA NIM: подключение DeepSeek-модели и benchmarks

## Ограничение достоверности

Сборка не выполняет сетевые запросы и не закрепляет название модели. Каталог NVIDIA NIM и
поддерживаемые параметры могут меняться. Скопируйте **точный model id** и пример OpenAI-compatible
endpoint из текущего NVIDIA API Catalog / code snippet. Провайдер намеренно откажется запускаться
без явного `NVIDIA_NIM_MODEL`.

## Установка

```bash
python -m pip install -e ".[nvidia,dev]"
```

## Ключ и модель

Linux/macOS:

```bash
export NVIDIA_API_KEY="nvapi-..."
export NVIDIA_NIM_MODEL="точный/model-id-из-NVIDIA"
export NVIDIA_NIM_BASE_URL="https://integrate.api.nvidia.com/v1"
```

PowerShell:

```powershell
$env:NVIDIA_API_KEY="nvapi-..."
$env:NVIDIA_NIM_MODEL="точный/model-id-из-NVIDIA"
$env:NVIDIA_NIM_BASE_URL="https://integrate.api.nvidia.com/v1"
```

Ключ также можно хранить в UTF-8 файле с правами `0600` и передать через
`--nvidia-api-key-file`. Ключ не принимается как буквальное CLI-значение.

## Один безопасный пилот

```bash
math-research-agent \
  "Prove that n^3 - n is divisible by 6 for every integer n." \
  --llm-provider nvidia-nim \
  --nvidia-model "$NVIDIA_NIM_MODEL" \
  --nvidia-base-url "$NVIDIA_NIM_BASE_URL" \
  --nvidia-temperature 0.3 \
  --nvidia-max-tokens 4096 \
  --nvidia-json-mode auto \
  --nvidia-thinking-mode model-default \
  --nvidia-max-retries 0 \
  --nvidia-max-api-requests 20 \
  --profile \
  --metrics-json nvidia-pilot.json
```

`model-default` не отправляет неподтверждённый vendor-specific thinking payload. Включайте
`extra-body` только когда code snippet именно выбранной NIM-модели документирует объект
`thinking`. Некоторые reasoning-модели требуют `--nvidia-temperature none`.

## Live contract test

Тест делает один реальный запрос и включается только явно:

```bash
MRA_RUN_EXTERNAL_NVIDIA_TESTS=1 \
NVIDIA_API_KEY="$NVIDIA_API_KEY" \
NVIDIA_NIM_MODEL="$NVIDIA_NIM_MODEL" \
NVIDIA_NIM_BASE_URL="$NVIDIA_NIM_BASE_URL" \
python -m pytest -q tests/test_real_nvidia_nim_external.py -m external
```

## Agent benchmark

```bash
math-research-benchmark benchmarks/examples/deepseek_formal_smoke.jsonl \
  --mode agent \
  --attempts 1 \
  --llm-provider nvidia-nim \
  --nvidia-model "$NVIDIA_NIM_MODEL" \
  --nvidia-base-url "$NVIDIA_NIM_BASE_URL" \
  --nvidia-temperature 0.3 \
  --nvidia-json-mode auto \
  --nvidia-thinking-mode model-default \
  --nvidia-max-retries 0 \
  --nvidia-max-api-requests 100 \
  --json nvidia-agent.json \
  --markdown nvidia-agent.md
```

Сначала используйте `--attempts 1`. Один agent attempt может включать несколько запросов.

## Formal benchmark

Для `FORMAL` нужен локальный Lean/Mathlib. NIM только генерирует proof term; истинность подтверждает
тот же `LeanCLIProofChecker`.

```bash
math-research-benchmark benchmarks/examples/deepseek_formal_smoke.jsonl \
  --mode agent \
  --attempts 1 \
  --llm-provider nvidia-nim \
  --nvidia-model "$NVIDIA_NIM_MODEL" \
  --nvidia-base-url "$NVIDIA_NIM_BASE_URL" \
  --llm-formal \
  --lean-command "lake env lean" \
  --lean-project-dir "$MATHLIB_PROJECT" \
  --nvidia-max-retries 0 \
  --nvidia-max-api-requests 100 \
  --json nvidia-formal.json \
  --markdown nvidia-formal.md
```

Если Lean probe не проходит, benchmark останавливается **до** платного formal-вызова.

## Raw formal baseline

```bash
math-research-benchmark benchmarks/examples/deepseek_formal_smoke.jsonl \
  --mode raw-formal \
  --attempts 1 \
  --llm-provider nvidia-nim \
  --nvidia-model "$NVIDIA_NIM_MODEL" \
  --lean-command "lake env lean" \
  --lean-project-dir "$MATHLIB_PROJECT" \
  --nvidia-max-retries 0 \
  --nvidia-max-api-requests 100 \
  --json nvidia-raw-formal.json \
  --markdown nvidia-raw-formal.md
```

## Совместимость параметров

- `--nvidia-json-mode auto` сначала пробует `response_format`, затем повторяет prompt-only только
  при совместимой ошибке endpoint.
- `--nvidia-token-parameter` поддерживает `max_tokens` и `max_completion_tokens`.
- reasoning content не возвращается в agent logic и не сохраняется; telemetry хранит только длину
  и SHA-256 digest.
- `--nvidia-max-api-requests` требует `--nvidia-max-retries 0`, чтобы SDK retries не обходили cap.
