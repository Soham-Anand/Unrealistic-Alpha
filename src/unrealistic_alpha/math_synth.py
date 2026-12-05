"""First-party SymPy/SciPy verified Pure & Applied Math generator (Apache-2.0, zero external rights).

Generates diverse symbolic, calculus, linear algebra, ODE, combinatorics, and applied STEM
problems verified via SymPy at generation time, alongside negative direct-answer calibration
examples so compact 449M models do not over-trigger <tool_call> on simple arithmetic or chat.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterator
from typing import Any

import sympy as sp

_X = sp.Symbol("x", real=True)
_T = sp.Symbol("t", positive=True)


def _format_tool_turn(thought: str, code: str, stdout_val: str, final_ans: str) -> tuple[str, str]:
    """Build assistant tool-call content and canonical answer explanation."""
    tool_json = json.dumps({"name": "python", "args": {"code": code}}, ensure_ascii=False)
    assistant = (
        f"<think>{thought}</think>\n"
        f"<tool_call>{tool_json}</tool_call>\n"
        f"<tool_response>{stdout_val}</tool_response>\n"
        f"Answer: {final_ans}"
    )
    return assistant, final_ans


def _gen_quadratic(rng: random.Random) -> dict[str, Any]:
    r1 = rng.randint(-30, 30)
    r2 = rng.randint(-30, 30)
    a = rng.choice([1, 1, 2, 3, 4, 5, -1, -2, -3])
    expr = sp.expand(a * (_X - r1) * (_X - r2))
    roots = sorted([r1, r2])
    roots_str = f"x = {roots[0]}" if roots[0] == roots[1] else f"x = {roots[0]} or x = {roots[1]}"
    b_coef = expr.coeff(_X, 1)
    c_coef = expr.coeff(_X, 0)
    disc = int(b_coef**2 - 4 * a * c_coef)
    prompt = f"Solve the quadratic equation {sp.sstr(expr)} = 0 for real x."
    cot = (
        f"Compute the discriminant Δ = b^2 - 4ac = ({b_coef})^2 - 4({a})({c_coef}) = {disc}. "
        f"Factoring yields {sp.sstr(sp.factor(expr))} = 0, so {roots_str}."
    )
    code = f"import sympy as sp; x = sp.Symbol('x'); print(sorted(sp.solve({sp.sstr(expr)}, x)))"
    wrong = f"x = {roots[0] + 1} or x = {-roots[1]}"
    return {
        "topic": "algebra_quadratic",
        "prompt": prompt,
        "cot": cot,
        "code": code,
        "stdout": repr(roots),
        "answer": roots_str,
        "wrong": wrong,
        "needs_tool": False,
        "expected_regex": rf"{roots[0]}.*{roots[1]}" if roots[0] != roots[1] else rf"\b{roots[0]}\b",
    }


def _gen_calculus_deriv_integral(rng: random.Random) -> dict[str, Any]:
    c3 = rng.randint(-12, 12)
    c2 = rng.randint(-15, 15)
    c1 = rng.randint(-20, 20)
    c0 = rng.randint(-20, 20)
    poly = c3 * _X**3 + c2 * _X**2 + c1 * _X + c0
    if poly == 0:
        poly = 2 * _X**2 + 3 * _X + 1
    if rng.random() < 0.5:
        deriv = sp.diff(poly, _X)
        ans = sp.sstr(deriv)
        prompt = f"Compute the derivative d/dx ({sp.sstr(poly)})."
        cot = f"Apply the power rule term by term to {sp.sstr(poly)} to obtain {ans}."
        code = f"import sympy as sp; x = sp.Symbol('x'); print(sp.diff({sp.sstr(poly)}, x))"
        wrong = sp.sstr(sp.expand(deriv + 2 * _X))
        return {
            "topic": "calculus_derivative",
            "prompt": prompt,
            "cot": cot,
            "code": code,
            "stdout": ans,
            "answer": ans,
            "wrong": wrong,
            "needs_tool": False,
            "expected_regex": re_escape_sympy(ans),
        }

    lo = rng.randint(-2, 1)
    hi = lo + rng.randint(2, 4)
    val = sp.integrate(poly, (_X, lo, hi))
    antideriv = sp.integrate(poly, _X)
    ans = str(val)
    prompt = f"Evaluate the definite integral of f(x) = {sp.sstr(poly)} from x = {lo} to x = {hi}."
    cot = (
        f"An antiderivative is F(x) = {sp.sstr(antideriv)}. "
        f"Evaluating F({hi}) - F({lo}) gives {ans}."
    )
    code = f"import sympy as sp; x = sp.Symbol('x'); print(sp.integrate({sp.sstr(poly)}, (x, {lo}, {hi})))"
    wrong = str(val + rng.choice([2, -3, 5]))
    return {
        "topic": "calculus_integral",
        "prompt": prompt,
        "cot": cot,
        "code": code,
        "stdout": ans,
        "answer": ans,
        "wrong": wrong,
        "needs_tool": True,
        "expected_regex": rf"\b{re_escape_literal(ans)}\b",
    }


def _gen_linear_system(rng: random.Random) -> dict[str, Any]:
    x_val = rng.randint(-20, 20)
    y_val = rng.randint(-20, 20)
    a1, b1 = rng.randint(1, 12), rng.randint(1, 12)
    a2, b2 = rng.randint(1, 12), rng.randint(-12, -1)
    rhs1 = a1 * x_val + b1 * y_val
    rhs2 = a2 * x_val + b2 * y_val
    mat = sp.Matrix([[a1, b1], [a2, b2]])
    det = int(mat.det())
    sol = list(sp.linsolve((sp.Eq(a1 * _X + b1 * sp.Symbol("y"), rhs1), sp.Eq(a2 * _X + b2 * sp.Symbol("y"), rhs2)), _X, sp.Symbol("y")))[0]
    ans = f"x = {sol[0]}, y = {sol[1]}"
    prompt = f"Solve the 2x2 linear system: {a1}*x + {b1}*y = {rhs1} and {a2}*x + ({b2})*y = {rhs2}."
    cot = f"Determinant D = ({a1})({b2}) - ({b1})({a2}) = {det} != 0. By elimination / Cramer's rule, {ans}."
    code = (
        "import sympy as sp; x, y = sp.symbols('x y'); "
        f"print(list(sp.linsolve([sp.Eq({a1}*x+{b1}*y,{rhs1}), sp.Eq({a2}*x+({b2})*y,{rhs2})], x, y))[0])"
    )
    wrong = f"x = {sol[0] + 1}, y = {sol[1] - 1}"
    return {
        "topic": "linear_algebra",
        "prompt": prompt,
        "cot": cot,
        "code": code,
        "stdout": repr(tuple(int(v) for v in sol)),
        "answer": ans,
        "wrong": wrong,
        "needs_tool": True,
        "expected_regex": rf"{int(sol[0])}.*{int(sol[1])}",
    }


def _gen_ode_growth_decay(rng: random.Random) -> dict[str, Any]:
    k = rng.randint(1, 25)
    y0 = rng.randint(2, 60)
    t_eval = rng.randint(1, 8)
    y_fn = sp.Function("y")
    ode = sp.Eq(sp.Derivative(y_fn(_T), _T), -k * y_fn(_T))
    sol = sp.dsolve(ode, ics={y_fn(0): y0})
    exact_expr = sp.simplify(sol.rhs.subs(_T, t_eval))
    ans = sp.sstr(exact_expr)
    prompt = f"Solve dy/dt = -{k}*y(t) with initial condition y(0) = {y0}, and find exact y({t_eval})."
    cot = f"Separating variables yields y(t) = {y0}*exp(-{k}*t). Substituting t = {t_eval} gives y({t_eval}) = {ans}."
    code = f"import sympy as sp; print({y0}*sp.exp(-{k}*{t_eval}))"
    wrong = f"{y0}*exp({k * t_eval})"
    return {
        "topic": "ode",
        "prompt": prompt,
        "cot": cot,
        "code": code,
        "stdout": ans,
        "answer": ans,
        "wrong": wrong,
        "needs_tool": False,
        "expected_regex": re_escape_sympy(ans),
    }


def _gen_applied_physics_engineering(rng: random.Random) -> dict[str, Any]:
    choice = rng.randint(0, 2)
    if choice == 0:
        # Kinematics: v = sqrt(v0^2 + 2*a*dx)
        v0 = rng.randint(0, 80)
        a = rng.randint(2, 35)
        dx = rng.randint(10, 500)
        val = sp.sqrt(v0**2 + 2 * a * dx)
        num = f"{float(val.evalf()):.4f}"
        prompt = f"A spacecraft accelerates from v0 = {v0} m/s at a = {a} m/s^2 over distance dx = {dx} m. Compute final speed v in m/s."
        cot = f"Use v^2 = v0^2 + 2*a*dx = {v0}^2 + 2*{a}*{dx} = {v0**2 + 2 * a * dx}, so v = sqrt({v0**2 + 2 * a * dx}) ≈ {num} m/s."
        code = f"import math; print(f'{{math.sqrt({v0}**2 + 2*{a}*{dx}):.4f}}')"
        wrong = f"{float(val.evalf()) + 12.5:.4f} m/s"
        return {
            "topic": "applied_physics_kinematics",
            "prompt": prompt,
            "cot": cot,
            "code": code,
            "stdout": num,
            "answer": f"{num} m/s",
            "wrong": wrong,
            "needs_tool": True,
            "expected_regex": re_escape_literal(num[:4]),
        }
    if choice == 1:
        # Thermodynamics Carnot efficiency: eta = 1 - Tc / Th
        tc = rng.randrange(250, 400, 10)
        th = tc + rng.randrange(200, 600, 50)
        eta = sp.Rational(th - tc, th)
        pct = f"{float(eta * 100):.2f}%"
        prompt = f"Compute the maximum Carnot thermal efficiency for reservoirs Tc = {tc} K and Th = {th} K."
        cot = f"Carnot efficiency eta = 1 - Tc/Th = 1 - {tc}/{th} = {eta} = {pct}."
        code = f"print(f'{{(1 - {tc}/{th})*100:.2f}}%')"
        wrong = f"{float(tc / th * 100):.2f}%"
        return {
            "topic": "applied_thermo_carnot",
            "prompt": prompt,
            "cot": cot,
            "code": code,
            "stdout": pct,
            "answer": pct,
            "wrong": wrong,
            "needs_tool": True,
            "expected_regex": re_escape_literal(pct[:4]),
        }
    # Electrical LC resonance: f0 = 1 / (2*pi*sqrt(L*C))
    l_mh = rng.randint(1, 250)
    c_uf = rng.randint(1, 250)
    freq = 1.0 / (2.0 * math.pi * math.sqrt((l_mh * 1e-3) * (c_uf * 1e-6)))
    ans = f"{freq:.2f} Hz"
    prompt = f"An LC tank circuit has inductance L = {l_mh} mH and capacitance C = {c_uf} uF. Compute resonant frequency f0 in Hz."
    cot = f"Apply f0 = 1 / (2*pi*sqrt(L*C)) with L = {l_mh}e-3 H and C = {c_uf}e-6 F, giving {ans}."
    code = f"import math; print(f'{{1/(2*math.pi*math.sqrt(({l_mh}e-3)*({c_uf}e-6))):.2f}} Hz')"
    wrong = f"{freq * 2.0:.2f} Hz"
    return {
        "topic": "applied_ee_resonance",
        "prompt": prompt,
        "cot": cot,
        "code": code,
        "stdout": ans,
        "answer": ans,
        "wrong": wrong,
        "needs_tool": True,
        "expected_regex": re_escape_literal(f"{freq:.1f}"[:4]),
    }


def _gen_simple_direct_negative(rng: random.Random) -> dict[str, Any]:
    """Direct arithmetic & concept checks trained WITHOUT <tool_call> to calibrate tool triggering."""
    kind = rng.randint(0, 2)
    if kind == 0:
        a, b = rng.randint(2, 150), rng.randint(2, 150)
        ans = str(a + b)
        return {
            "topic": "negative_direct_arith",
            "prompt": f"What is {a} + {b}?",
            "cot": f"{a} + {b} equals {ans}.",
            "code": "",
            "stdout": ans,
            "answer": ans,
            "wrong": str(a + b + 3),
            "needs_tool": False,
            "is_negative_calibration": True,
            "expected_regex": rf"\b{ans}\b",
        }
    if kind == 1:
        a, b = rng.randint(2, 30), rng.randint(2, 30)
        ans = str(a * b)
        return {
            "topic": "negative_direct_mult",
            "prompt": f"Calculate {a} * {b} directly.",
            "cot": f"{a} multiplied by {b} is {ans}.",
            "code": "",
            "stdout": ans,
            "answer": ans,
            "wrong": str(a * b + 1),
            "needs_tool": False,
            "is_negative_calibration": True,
            "expected_regex": rf"\b{ans}\b",
        }
    facts = [
        ("State Newton's second law concisely.", "Newton's second law states that net force equals the time rate of change of momentum, F = dp/dt (or F = ma for constant mass).", r"F\s*=\s*(?:ma|dp/dt)"),
        ("In one sentence, what is the Pythagorean theorem?", "In a right triangle with legs a, b and hypotenuse c, the squared hypotenuse equals a^2 + b^2 = c^2.", r"a\^2\s*\+\s*b\^2\s*=\s*c\^2"),
        ("Define the derivative of a smooth function at a point.", "The derivative measures the instantaneous rate of change (tangent slope) lim_{h->0} (f(x+h) - f(x))/h.", r"rate of change|tangent slope"),
    ]
    prompt, ans, pat = rng.choice(facts)
    return {
        "topic": "negative_direct_concept",
        "prompt": prompt,
        "cot": ans,
        "code": "",
        "stdout": ans,
        "answer": ans,
        "wrong": "Unclear; invoke external solver.",
        "needs_tool": False,
        "is_negative_calibration": True,
        "expected_regex": pat,
    }


def re_escape_literal(s: str) -> str:
    import re

    return re.escape(s)


def re_escape_sympy(s: str) -> str:
    import re

    # Allow flexible whitespace around + / - operators printed by SymPy vs natural math
    esc = re.escape(s.strip())
    return esc.replace(r"\ ", r"\s*").replace(r"\+", r"\s*\+\s*").replace(r"\-", r"\s*-\s*")


_GENERATORS = (
    _gen_quadratic,
    _gen_calculus_deriv_integral,
    _gen_linear_system,
    _gen_ode_growth_decay,
    _gen_applied_physics_engineering,
    _gen_simple_direct_negative,
)


def generate_math_records(count: int, seed: int = 42, split: str = "train") -> list[dict[str, Any]]:
    """Generate `count` deterministic SymPy-verified math records (eval split uses disjoint seed offset)."""
    offset = 100_000 if split == "eval" else (50_000 if split == "posttrain" else 0)
    rng = random.Random(seed + offset)
    records: list[dict[str, Any]] = []
    for i in range(count):
        if split == "eval":
            gen = _GENERATORS[i % len(_GENERATORS)]
        else:
            # ~20% negative direct-solve calibration, 80% pure + applied STEM math
            gen = _gen_simple_direct_negative if (i % 5 == 4) else _GENERATORS[i % (len(_GENERATORS) - 1)]
        records.append(gen(rng))
    return records


def iter_sympy_pretrain_documents(seed: int = 42, batch_size: int = 256) -> Iterator[dict[str, Any]]:
    """Infinite deterministic stream of first-party SymPy derivations for Stage 1/2 pre-training."""
    batch_idx = 0
    while True:
        records = generate_math_records(batch_size, seed=seed + batch_idx * 997, split="train")
        for rec in records:
            if rec.get("is_negative_calibration"):
                text = (
                    f"Worked Quick Exercise ({rec['topic']}):\n"
                    f"Question: {rec['prompt']}\n"
                    f"Direct Solution: {rec['answer']}\n"
                    f"Verification: {rec['cot']}"
                )
            elif rec["needs_tool"] and rec["code"]:
                text = (
                    f"Applied & Symbolic Mathematics Problem ({rec['topic']}):\n"
                    f"Problem: {rec['prompt']}\n"
                    f"Reasoning: {rec['cot']}\n"
                    f"Symbolic Verification (`sympy`/Python): `{rec['code']}` -> `{rec['stdout']}`\n"
                    f"Verified Answer: {rec['answer']}"
                )
            else:
                text = (
                    f"Mathematics Derivation ({rec['topic']}):\n"
                    f"Problem: {rec['prompt']}\n"
                    f"Step-by-step Derivation: {rec['cot']}\n"
                    f"Final Answer: {rec['answer']}"
                )
            yield {
                "text": text,
                "license": "Apache-2.0",
                "source": "first_party_sympy",
                "topic": rec["topic"],
            }
        batch_idx += 1


def iter_sympy_sft_conversations(count: int = 12_000, seed: int = 42) -> list[dict[str, Any]]:
    """Curate verified SymPy CoT, <tool_call> TIR, and negative direct-answer ChatML SFT items."""
    records = generate_math_records(count, seed=seed, split="posttrain")
    items: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("is_negative_calibration"):
            assistant = rec["answer"]
            cap = "direct_calibration"
        elif rec["needs_tool"] and rec["code"]:
            assistant, _ = _format_tool_turn(rec["cot"], rec["code"], rec["stdout"], rec["answer"])
            cap = "tool_call"
        else:
            assistant = f"<think>{rec['cot']}</think>\n{rec['answer']}"
            cap = "compact_cot"
        items.append(
            {
                "messages": [
                    {"role": "user", "content": rec["prompt"]},
                    {"role": "assistant", "content": assistant},
                ],
                "source": "first_party_sympy",
                "capability": cap,
            }
        )
    return items


def iter_sympy_dpo_pairs(count: int = 6_000, seed: int = 42) -> list[dict[str, Any]]:
    """Build deterministic DPO pairs (SymPy-verified derivation vs perturbed incorrect rollout)."""
    from unrealistic_alpha.post_train_prep import format_chatml

    records = generate_math_records(count, seed=seed + 7, split="posttrain")
    pairs: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("is_negative_calibration"):
            chosen_txt = rec["answer"]
            # Penalize unnecessary <tool_call> verbosity or wrong simple answer
            rejected_txt = f'<tool_call>{{"name": "python", "args": {{"code": "print(0)"}}}}</tool_call>\n{rec["wrong"]}'
        elif rec["needs_tool"] and rec["code"]:
            chosen_txt, _ = _format_tool_turn(rec["cot"], rec["code"], rec["stdout"], rec["answer"])
            rejected_txt = f"<think>Estimating roughly without computing exactly.</think>\nAnswer: {rec['wrong']}"
        else:
            chosen_txt = f"<think>{rec['cot']}</think>\n{rec['answer']}"
            rejected_txt = f"<think>Skipping steps directly.</think>\n{rec['wrong']}"
        pairs.append(
            {
                "prompt": format_chatml([{"role": "user", "content": rec["prompt"]}]) + "<|im_start|>assistant\n",
                "chosen": chosen_txt + "<|im_end|>\n",
                "rejected": rejected_txt + "<|im_end|>\n",
                "source": "first_party_sympy_dpo",
            }
        )
    return pairs
