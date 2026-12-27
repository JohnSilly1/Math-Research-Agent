# Доказательная карта первопричин v0.11.4

## Баг 1

**Наблюдение:** `response_sha256=e3b0c442...`.

**Доказанный факт:** parser получил пустой `content`; это digest пустой строки.

**Кодовый факт:** provider извлекал `reasoning_content`, но JSON parser использовал только
`content`.

**Не доказано старым отчётом:** что reasoning содержал готовый финальный JSON. Старые логи не
показывали `finish_reason` и длины каналов.

**Конструктивный тест:** mock message с `content=""` и JSON во втором канале до исправления падал;
после исправления проходит только при Pydantic validation.

**Корневая правка:** schema-gated multi-channel extraction + token-exhaustion telemetry.

## Баг 2

**Наблюдение:** `SYMBOLIC / unresolved / confidence=0.00`.

**Опровергнутая гипотеза:** confidence не вычислялся произведением obligations.

**Доказанный кодовый факт:** `UNRESOLVED` безусловно возвращал `0.0`.

**Конструктивный тест:** satisfaction и side conditions имеют SYMBOLIC, completeness отсутствует;
новый отчёт возвращает validity `0.75`, completeness `0.00`, не меняя unresolved verdict.

**Корневая правка:** confidence profile по proof obligations вместо одного двусмысленного числа.

## Баг 3

**Наблюдение:** optimization -> divisibility, functional equation -> generic factorization.

**Доказанный кодовый факт:** `tests_to_run` из LLM проходил только name normalization; semantic
input compatibility отсутствовала и в allocator, и в runner.

**Конструктивный тест:** LLM-кандидат намеренно запрашивает три несовместимых generic tool. Новый
policy отклоняет их при generation; после ручной мутации списка allocator и runner снова блокируют
их.

**Корневая правка:** единый ResearchContract-aware routing policy на всех трёх границах.
