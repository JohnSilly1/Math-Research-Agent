# Math Research Agent v0.11.1 — IMO readiness hotfix

Исправления:

1. `ClaimParser` теперь распознаёт prefix-формы `For all integers n, ...`, Unicode-степени и минусы, а также `6 divides ...`.
2. LLM больше не может превратить свободный текст в имя инструмента. Неизвестные имена отклоняются; для типизированных утверждений включается детерминированный fallback tool plan.
3. Повторяющиеся эквивалентные гипотезы объединяются, а альтернативные маршруты и тесты сохраняются.
4. Structured prompt явно ограничивает `tests_to_run` зарегистрированными идентификаторами.
5. Добавлены regression-тесты по реальному DeepSeek run.

Проверки: 164 passed, 4 skipped; compileall; deterministic symbolic smoke test.
