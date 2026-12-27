# Math Research Agent v0.12.0 — Industrial Completeness Closure

## Что изменено

v0.12.0 закрывает следующий bottleneck PBAE без создания собственного универсального inference engine. Для тех классов ограничений, где уже существуют зрелые решатели, PBAE делегирует доказательство пустоты дополнения кандидата внешнему математическому backend-слою:

- **SymPy Gröbner basis** — точное доказательство несовместности полиномиальных равенств через unit ideal и Rabinowitsch encoding кандидата-дополнения;
- **Z3 SMT** — опциональный backend для целочисленных/вещественных неравенств, дизъюнктивного case-analysis и модульных ограничений;
- собственный PBAE остаётся ответственным за functional-equation IR, quantifier reasoning над семействами функций, mining необходимых инвариантов, adversarial audit и ProofDAG provenance.

Ни SAT-модель, ни `unknown`, ни timeout, ни unsupported translation не становятся математическим evidence. Только точный `UNSAT`-сертификат, связанный с conservative source-derived IR, может закрыть `candidate_completeness`/`candidate_necessity`.

## Новый conservative algebraic IR

`AlgebraicConstraintIRBuilder` переводит только узкий безопасный класс исходных условий:

- `find_all` / `classify` / `solve_equation`;
- один явно квантифицированный числовой параметр;
- область `integer` или `real` должна быть явно связана именно с этим параметром в исходном тексте;
- поддерживаются полиномиальные атомы над рациональными коэффициентами;
- `floor`, суммы, функции, перестановки, логарифмы, корни и другие неподдержанные конструкции остаются вне IR;
- дизъюнкции не угадываются;
- деление на выражение с переменной запрещено;
- LLM-generated assumptions не могут сузить domain solver-а.

Ограничения можно добавлять из PBAE-инвариантов только если они уже `verified` на уровне не ниже `SYMBOLIC` и имеют разрешённый структурированный сертификат. Проза повторно не парсится.

## Gröbner complement closure

Для конечного кандидата `{c1,...,ck}` дополнение кодируется как

`G(x)=Π(x-ci) != 0`.

Через Rabinowitsch trick добавляется новая переменная `u` и равенство

`u*G(x)-1=0`.

Если Gröbner basis исходных полиномиальных равенств вместе с этим равенством содержит ненулевую константу, ideal равен единичному и система не имеет решений даже над алгебраическим замыканием. Следовательно, решений вне кандидата нет ни над `R`, ни над `Z`.

Обратное направление **не используется**: non-unit basis не означает существование допустимого real/integer witness.

Proof-producing Gröbner computation выполняется в отдельном Python subprocess с JSON stdin/stdout и жёстким kill-timeout. В subprocess передаются не строки выражений, а точные рациональные coefficient vectors; worker не делает `sympify`/`eval` над входными математическими строками.

## SMT backend

`Z3SMTComplementBackend` является опциональным и включается через extra:

```powershell
python -m pip install -e ".[deepseek,dev,smt]"
```

Он переводит уже проверенный SymPy IR в Z3 AST, добавляет candidate complement и только verified modular invariants. Только `unsat` создаёт exact completeness certificate. `sat` не превращается автоматически в контрпример: модель должна была бы пройти независимую candidate/witness verification. `unknown` также ничего не доказывает.

В build-контейнере v0.12.0 пакет `z3-solver` отсутствовал и сеть была недоступна, поэтому runtime Z3 path **не заявляется как проверенный в этой сборочной среде**. Есть conditional regression test: при наличии Z3 он обязан закрыть `n^2 <= 1` с кандидатом `{-1,0,1}`; без Z3 backend обязан вернуть явный `UNAVAILABLE`.

## Общий solver budget

Gröbner и SMT больше не получают по полному timeout каждый. Они делят один exact-closure budget, причём PBAE передаёт только остаток своего общего stage deadline после invariant mining. Если Gröbner исчерпал бюджет, SMT получает диагностический `TIMEOUT/not_invoked`, а не новый полный временной лимит.

## Held-out completeness validation

Добавлен `math-research-validate-completeness-slice` и каталог `benchmarks/external_completeness/`.

Validator предназначен для настоящего held-out slice из **miniF2F** или **PutnamBench** и требует:

- test/validation/heldout split;
- completeness/find_all/classify tag;
- `metadata.training_eligible=false`;
- upstream id;
- SHA-256 нормализованного authoritative problem text;
- отсутствие exact/near duplicate с development canary и внутри slice.

В репозиторий намеренно не добавлены выдуманные внешние задачи. В build environment не было authoritative miniF2F/PutnamBench corpus, поэтому v0.12.0 не заявляет внешнюю generalization. Validator — это gate, а не замена реальному held-out dataset.

## Баги, найденные до первого live API test

При статическом и adversarial проходе были обнаружены и закрыты следующие классы проблем:

1. **Domain contamination.** Solver мог бы взять `integer` из посторонней фразы/LLM assumptions и ошибочно сузить реальную переменную. Domain теперь связан с конкретным quantified variable и только с immutable source.
2. **Search-variable over-tokenization.** Problem decomposer мог превратить `find all integers n such that ...` в набор слов вместо параметра `n`; добавлен source-first extraction, включая `n ∈ Z`, `n \\in \\mathbb{Z}`, `x ∈ R`.
3. **Groebner SAT/domain unsoundness.** Non-unit basis никогда не повышается до witness/closure; используется только sound complex-UNSAT => real/integer-UNSAT направление.
4. **Order constraints accidentally treated as equalities.** Gröbner отказывается от `<,<=,>,>=,!=`; они делегируются SMT.
5. **Untrusted second parser in worker.** Строковая передача SymPy expressions заменена рациональными coefficient vectors.
6. **Solver hang.** Gröbner выполняется в killable subprocess с hard timeout.
7. **`multiprocessing.spawn` REPL/Windows failure.** Первоначальная isolation-схема была заменена standalone subprocess; она работает из CLI, `python -`, REPL и Windows без импорта `<stdin>` как main module.
8. **Queue feeder / huge basis risk.** Убран multiprocessing Queue; stdout envelope bounded, basis preview ограничен и имеет digest.
9. **Sequential timeout multiplication.** Gröbner+SMT делят один deadline вместо двух полных timeout.
10. **ProofDAG provenance regression.** Industrial closure не удаляет независимый ранее найденный exact invariant: оба verified support node сохраняются.
11. **Held-out leakage/overlap.** Validator отклоняет training split, training-eligible cases, forged source hash, exact overlap и near-duplicate development cases.

## Проверка

Перед упаковкой выполняются:

- focused industrial-closure tests;
- v0.11.8/v0.11.9 PBAE/lifecycle regressions;
- полный `pytest`;
- `compileall`;
- CLI startup/help;
- stdin/REPL Gröbner probe;
- randomized differential probe для конечных наборов целых корней;
- wheel/source archive integrity и повторный тест извлечённого архива.

Точные итоговые числа записываются в `BUILD_INFO.txt` после финального packaging gate.
