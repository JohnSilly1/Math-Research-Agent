# MRA v0.12.0 — карта доказательств Industrial Completeness Closure

## Архитектурное утверждение

v0.12.0 не строит новый универсальный самописный Constraint Rule Engine. Exact complement closure делегируется зрелым solver backend-ам там, где задача допускает sound finite algebraic encoding.

```text
Problem source
  -> source-bound quantifier/domain extraction
  -> conservative AlgebraicConstraintIR
  -> PBAE verified invariants (optional necessary constraints)
  -> candidate complement
       -> Groebner unit-ideal UNSAT
       -> Z3 SMT UNSAT
  -> exact complement certificate
  -> verified PBAE invariant node
  -> ProofDAG closure
```

## Trust boundary

Доказательный путь допускает promotion только при выполнении всех условий:

1. candidate является integrity-checked `TypedCandidate`;
2. task kind и representation поддерживаются backend-ом;
3. quantified variable/domain явно следуют из исходной формулировки;
4. source constraints переводятся conservative parser-ом без исполнения кода;
5. дополнительные invariants уже verified `>= SYMBOLIC`;
6. backend возвращает exact `CLOSED`;
7. certificate содержит `complement_empty=true`;
8. verification level не ниже `SYMBOLIC`;
9. PBAE adversarial audit не оставляет блокирующую атаку незакрытой.

`SAT`, `UNKNOWN`, `UNSUPPORTED`, `UNAVAILABLE`, `TIMEOUT`, `ERROR` не могут создать completeness evidence.

## Gröbner soundness argument

Пусть исходные необходимые равенства задаются полиномами `f_i(x)=0`, а finite candidate `C={c_i}`. Решение вне candidate удовлетворяет `G(x)=Π(x-c_i) != 0`. Существование такого решения эквивалентно существованию `u` с `uG(x)-1=0`.

Если ideal `<f_1,...,f_m,uG-1>` содержит `1`, система несовместна над algebraic closure. Значит она несовместна и на любом подмножестве, в частности над `R` и `Z`. Поэтому unit ideal является sound absence certificate.

Non-unit ideal не используется в обратную сторону, так как комплексное решение может не быть real/integer, а omission source constraints намеренно расширяет допустимое множество.

## SMT soundness policy

SMT backend строит constraints только из уже проверенного IR. Для integer domain можно добавлять лишь modular invariants с сертификатом `complete_residue_exhaustion`. Кандидат-дополнение задаётся `x != c_i`.

- `unsat` => complement empty;
- `sat` => diagnostic only;
- `unknown` => diagnostic only;
- model => не становится witness без независимой проверки.

## External-generalization gate

Три IMO canary остаются development regression, а не доказательством generic closure. Для внешнего доверия нужен отдельный slice miniF2F/PutnamBench, который не использовался при ручной отладке. Validator проверяет source/split/tags/training eligibility/upstream id/hash и overlap с development set.

До появления реального authoritative external manifest статус проекта должен формулироваться так:

> Industrial closure architecture verified locally; external generic completeness generalization not yet established.

## Не закрытые области

Industrial backends пока не решают автоматически:

- quantification over arbitrary functions;
- functional-equation family completeness;
- higher-order logic;
- arbitrary floor/permutation combinatorics;
- transcendental classification;
- multi-variable candidate representations вне текущего conservative IR;
- formal proof production в Lean из solver certificate.

Для этих областей остаются PBAE functional-equation IR, invariant mining, adversarial obligations, ProofDAG и будущие verified translators/certificates.
