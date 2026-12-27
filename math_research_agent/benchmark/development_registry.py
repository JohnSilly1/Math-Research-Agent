from __future__ import annotations

import hashlib

"""Built-in anti-leakage registry for development regression problems.

This module is intentionally packaged with the library.  External held-out validation must not
depend on callers remembering to pass the local benchmark manifests, because those top-level
JSONL files are not guaranteed to be present in a wheel installation.  The entries below are
the unique source problem texts used by the current IMO development/pilot manifests.

The registry is an evaluation-governance guard only; it is never used for candidate generation,
search guidance, or training.
"""

DEVELOPMENT_PROBLEM_TEXTS: tuple[str, ...] = (
    'For a given positive integer $N$, Henry writes the quotient of $ab$ divided by $N+1$ on the board for each integer pair $(a,b)$ where $1\\le a,b\\le N$. Find all $N$ such that the sum of the $N^2$ numbers Henry wrote on the board is $\\frac{N^3-N^2+2}{4}$.',
    'Given a positive integer $a$, let $\\pi:\\{1,2,\\ldots , a\\}\\to\\{1,2,\\ldots , a\\}$ be a bijection. Find the minimum possible value of $\\sum_{i=1}^{a}{\\left\\lfloor \\frac{\\pi(i)}{i} \\right\\rfloor}$.',
    'Find all functions $g:\\mathbb{R}\\rightarrow\\mathbb{R}$ which is not a linear function and satisfies\n\n\\[\n4g\\left(x^{2}y+y^{2}z+z^{2}x\\right)-(g(y)-g(x))(g(z)-g(y))(g(x)-g(z))=4g\\left(xy^{2}+yz^{2}+zx^{2}\\right)\n\\]\n\nfor all real numbers $x,y,z$.',
    'Let $u \\ge 2$ be a given positive integer. Find the smallest real number $C$ such that for all real numbers $t$, $\\frac{t^{2^u}+1}{2} \\le (C(t-1)^2+t)^{2^{u-1}}$.',
    '$p, q, r, s$ are positive real numbers satisfying $(p+s)(r+q) = ps + qr$. Find the smallest possible value of\n\n\\[\n\\frac{p}{q} + \\frac{r}{p} + \\frac{s}{r} + \\frac{q}{s}.\n\\]',
    'Let $P$ be a function from the set of integers to itself such that for all integers $h, m$,\n\\[P^{h^2 + m^2}(h+m-1) = mP(m-1) + hP(h-1) + (h+m-1).\\]\nFind all possible functions $P$.',
    'Let $a_1, a_2, \\ldots, a_{2026}$ satisfy $3^i < a_i < 3^{i+1}$ for each $i$. For each $1\\le i\\le 2025$, define\n\\[\nA_i = \\sum_{1\\leqslant x\\leqslant i+1}\\prod_{y\\neq x}\\frac{a_{x}a_{y}-1}{a_{x}-a_{y}}.\n\\]\nFind all possible values of $\\sum_{i=1}^{2025} A_i^2$',
    'Let $x_0, x_1, \\ldots$ be a sequence of real numbers such that $x_0 = 0$, $x_1 = 1$, and for each integer $k \\geq 2$, there exists an integer $1 \\leq t \\leq k$ such that\n\\[ x_k = \\frac{x_{k-1} + \\dots + x_{k-t}}{t}. \\]\nFind the minimum possible value of $x_{2024} - x_{2025}$.',
    'Find the maximal value of\n\n\\[\nS=\\sqrt[3]{\\frac{x}{y+13}}+\\sqrt[3]{\\frac{y}{z+13}}+\\sqrt[3]{\\frac{z}{w+13}}+\\sqrt[3]{\\frac{w}{x+13}}\n\\]\n\nwhere $x,y,z,w$ are nonnegative real numbers which satisfy $x+y+z+w=340$.',
    'A real number $r$ is given, and there is a blackboard with $100$ distinct real numbers written on it. Sharon has three pieces of paper and writes numbers on the sheets of paper by the following rule:\n\nOn the first piece of paper, Sharon writes down every number of the form $f-g$, where $f$ and $g$ are (not necessarily distinct) numbers on the blackboard. Then she writes down every number of the form $3pqr$, where $p$ and $q$ are two (not necessarily distinct) numbers from the first paper. Finally Sharon writes down every number of the form $x^2+y^2-z^2-w^{2}$, where $x,y,z,w$ are four (not necessarily distinct) numbers written on the first piece of paper.\n\nFind all possible values of $r$ such that every number in the second paper also appears on the third piece of paper regardless of the numbers on the blackboard.',
)

DEVELOPMENT_PROBLEM_RAW_SHA256: frozenset[str] = frozenset(
    hashlib.sha256(text.encode("utf-8")).hexdigest()
    for text in DEVELOPMENT_PROBLEM_TEXTS
)
