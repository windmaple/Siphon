"""50-prompt medium-complexity correctness verification suite for Siphon.

Covers 6 domains with objective, automated verifiers:
  1. Multi-step arithmetic & word problems (10 prompts)
  2. Logic, deduction & reasoning (8 prompts)
  3. Code tracing, algorithms & debugging (10 prompts)
  4. World knowledge, history & geography (8 prompts)
  5. Science, physics, chemistry & CS theory (7 prompts)
  6. Structured extraction, JSON & instruction following (7 prompts)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import time
from typing import Any, Callable, Dict, List, Optional


@dataclass(frozen=True)
class EvalItem:
    id: int
    category: str
    prompt: str
    expected_desc: str
    check: Callable[[str], bool]
    max_tokens: int = 48


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def _has_number(val: str) -> Callable[[str], bool]:
    # Matches standalone number (with optional commas)
    v_clean = val.replace(",", "")
    pat = re.compile(rf"(?<![0-9.\-]){re.escape(v_clean)}(?![0-9])")

    def _fn(out: str) -> bool:
        cleaned = out.replace(",", "")
        return bool(pat.search(cleaned))

    return _fn


def _has_any(*needles: str) -> Callable[[str], bool]:
    lows = [n.lower() for n in needles]

    def _fn(out: str) -> bool:
        t = _norm(out)
        return any(n in t for n in lows)

    return _fn


def _has_all(*needles: str) -> Callable[[str], bool]:
    lows = [n.lower() for n in needles]

    def _fn(out: str) -> bool:
        t = _norm(out)
        return all(n in t for n in lows)

    return _fn


def _extract_json(out: str) -> Optional[Any]:
    # Strip markdown code fences if present
    s = out.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()
    # Try full parse, else first {...} or [...]
    for cand in [s]:
        try:
            return json.loads(cand)
        except Exception:
            pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i0 = s.find(open_c)
        i1 = s.rfind(close_c)
        if i0 != -1 and i1 > i0:
            try:
                return json.loads(s[i0 : i1 + 1])
            except Exception:
                pass
    return None


def _check_json(predicate: Callable[[Any], bool]) -> Callable[[str], bool]:
    def _fn(out: str) -> bool:
        obj = _extract_json(out)
        if obj is None:
            return False
        try:
            return bool(predicate(obj))
        except Exception:
            return False

    return _fn


EVAL_SUITE_50: List[EvalItem] = [
    # ------------------------------------------------------------------
    # 1. Multi-step arithmetic & word problems (10)
    # ------------------------------------------------------------------
    EvalItem(
        1,
        "math",
        "A store raises a $200 jacket's price by 25%, then discounts the new price by 20%. What is the final price in dollars? Reply with only the final number.",
        "200",
        _has_number("200"),
    ),
    EvalItem(
        2,
        "math",
        "Two trains start 330 km apart and travel toward each other at 60 km/h and 50 km/h. After how many hours do they meet? Reply with only the number.",
        "3",
        _has_number("3"),
    ),
    EvalItem(
        3,
        "math",
        "What is the remainder when 2^10 is divided by 7? Reply with only the integer.",
        "2",
        _has_number("2"),
    ),
    EvalItem(
        4,
        "math",
        "Pipe A fills a tank in 6 hours and Pipe B fills the same tank in 3 hours. Working together, how many hours do they take to fill the tank? Reply with only the number.",
        "2",
        _has_number("2"),
    ),
    EvalItem(
        5,
        "math",
        "Compute the sum of the first 10 positive odd integers (1 + 3 + 5 + ... + 19). Reply with only the number.",
        "100",
        _has_number("100"),
    ),
    EvalItem(
        6,
        "math",
        "What is the greatest common divisor (GCD) of 84 and 126? Reply with only the integer.",
        "42",
        _has_number("42"),
    ),
    EvalItem(
        7,
        "math",
        "How many ways can you choose 3 students from a group of 7 students? Reply with only the integer.",
        "35",
        _has_number("35"),
    ),
    EvalItem(
        8,
        "math",
        "Find the determinant of the 2x2 matrix [[5, 3], [2, 4]]. Reply with only the integer.",
        "14",
        _has_number("14"),
    ),
    EvalItem(
        9,
        "math",
        "Alice is twice as old as Bob. In 6 years, the sum of their ages will be 48. How old is Bob now? Reply with only the integer.",
        "12",
        _has_number("12"),
    ),
    EvalItem(
        10,
        "math",
        "Solve for the positive root x of the equation x^2 - 5x - 14 = 0. Reply with only the integer.",
        "7",
        _has_number("7"),
    ),
    # ------------------------------------------------------------------
    # 2. Logic, deduction & reasoning (8)
    # ------------------------------------------------------------------
    EvalItem(
        11,
        "logic",
        "In a race, Maya finished ahead of Liam, Noah finished ahead of Maya, and Olivia finished behind Liam. Who finished second? Reply with only the name.",
        "Maya",
        _has_any("maya"),
    ),
    EvalItem(
        12,
        "logic",
        "In a class of 30 students, 18 study French, 15 study Spanish, and 7 study both. How many students study neither language? Reply with only the integer.",
        "4",
        _has_number("4"),
    ),
    EvalItem(
        13,
        "logic",
        "If today is Wednesday, what day of the week will it be 100 days from today? Reply with only the day name.",
        "Friday",
        _has_any("friday"),
    ),
    EvalItem(
        14,
        "logic",
        "A drawer has 6 red socks, 8 blue socks, and 10 green socks in the dark. What is the minimum number of socks you must pull out to guarantee a matching pair? Reply with only the integer.",
        "4",
        _has_number("4"),
    ),
    EvalItem(
        15,
        "logic",
        "On an island, knights always tell the truth and knaves always lie. Person A says: 'At least one of us (A or B) is a knave.' What is A and what is B? Reply in the format 'A is a <role>, B is a <role>'.",
        "A is a knight, B is a knave",
        lambda s: ("knight" in _norm(s) and "knave" in _norm(s) and _norm(s).find("knight") < _norm(s).find("knave")),
    ),
    EvalItem(
        16,
        "logic",
        "Premise 1: All blorps are zinks. Premise 2: No zinks are quuxes. Does it logically follow that no blorps are quuxes? Reply with only Yes or No.",
        "Yes",
        _has_any("yes"),
    ),
    EvalItem(
        17,
        "logic",
        "Evaluate the boolean expression: (True AND False) OR (NOT False AND True). Reply with only True or False.",
        "True",
        _has_any("true"),
    ),
    EvalItem(
        18,
        "logic",
        "What is the next number in the sequence: 2, 6, 12, 20, 30, 42, ? Reply with only the integer.",
        "56",
        _has_number("56"),
    ),
    # ------------------------------------------------------------------
    # 3. Code tracing, algorithms & debugging (10)
    # ------------------------------------------------------------------
    EvalItem(
        19,
        "coding",
        "What does this Python code print?\n```python\ndef f(n):\n    return 1 if n <= 1 else n * f(n - 2)\nprint(f(6))\n```\nReply with only the printed integer.",
        "48",
        _has_number("48"),
    ),
    EvalItem(
        20,
        "coding",
        "What does this Python code print?\n```python\na = [1, 2, 3]\nb = a\nb.append(4)\nprint(len(a))\n```\nReply with only the integer.",
        "4",
        _has_number("4"),
    ),
    EvalItem(
        21,
        "coding",
        "In Python, what is the value of `sum(x * x for x in range(1, 5) if x % 2 == 0)`? Reply with only the integer.",
        "20",
        _has_number("20"),
    ),
    EvalItem(
        22,
        "coding",
        "What is the decimal value of the bitwise expression `(13 & 10) | 4`? Reply with only the integer.",
        "12",
        _has_number("12"),
    ),
    EvalItem(
        23,
        "coding",
        "Evaluate the Reverse Polish Notation (postfix) expression: `5 1 2 + 4 * + 3 -`. Reply with only the integer.",
        "14",
        _has_number("14"),
    ),
    EvalItem(
        24,
        "coding",
        "What is the worst-case time complexity of binary search on a sorted array of n elements? Reply with only Big-O notation (e.g. O(...)).",
        "O(log n)",
        _has_any("o(log n)", "o(logn)", "o(log(n))", "o(log_2 n)", "o(log2 n)", "o(\\log n)", "o(\\log(n))", "o(\\log_2 n)"),
    ),
    EvalItem(
        25,
        "coding",
        "What does this Python snippet print?\n```python\nd = {'a': 1, 'b': 2, 'c': 3}\nprint({v: k for k, v in d.items()}[2])\n```\nReply with only the printed character.",
        "b",
        lambda s: _norm(s).strip("'\"` .") == "b" or "'b'" in s or '"b"' in s or re.search(r"\bb\b", _norm(s)) is not None,
    ),
    EvalItem(
        26,
        "coding",
        "Given table `scores(team, pts)` with rows ('A', 10), ('A', 20), ('B', 5), ('B', 8), what team does `SELECT team FROM scores GROUP BY team HAVING SUM(pts) > 15` return? Reply with only the team letter.",
        "A",
        lambda s: re.search(r"\ba\b", _norm(s)) is not None,
    ),
    EvalItem(
        27,
        "coding",
        "For positive integer n, what does the expression `(n & (n - 1)) == 0` test? Reply in one short phrase.",
        "power of two",
        _has_any("power of 2", "power of two", "powers of 2", "powers of two"),
    ),
    EvalItem(
        28,
        "coding",
        "What does `len(set('mississippi'))` evaluate to in Python? Reply with only the integer.",
        "4",
        _has_number("4"),
    ),
    # ------------------------------------------------------------------
    # 4. World knowledge, history & geography (8)
    # ------------------------------------------------------------------
    EvalItem(
        29,
        "knowledge",
        "What is the capital city of Australia? Reply with only the city name.",
        "Canberra",
        _has_any("canberra"),
    ),
    EvalItem(
        30,
        "knowledge",
        "Which river flows directly through Cairo, Egypt? Reply with only the river name.",
        "Nile",
        _has_any("nile"),
    ),
    EvalItem(
        31,
        "knowledge",
        "Who wrote 'The Wealth of Nations' (published in 1776)? Reply with only the author's name.",
        "Adam Smith",
        _has_all("adam", "smith"),
    ),
    EvalItem(
        32,
        "knowledge",
        "In what year was the Peace of Westphalia signed, ending the Thirty Years' War? Reply with only the year.",
        "1648",
        _has_number("1648"),
    ),
    EvalItem(
        33,
        "knowledge",
        "Which mountain range forms the traditional physiographic boundary between Europe and Asia? Reply with only the range name.",
        "Ural Mountains",
        _has_any("ural"),
    ),
    EvalItem(
        34,
        "knowledge",
        "Which chemical element (atomic number 72) is named after the Latin name for Copenhagen? Reply with only the element name.",
        "Hafnium",
        _has_any("hafnium", "hf"),
    ),
    EvalItem(
        35,
        "knowledge",
        "Who invented the World Wide Web at CERN in 1989? Reply with only the person's name.",
        "Tim Berners-Lee",
        _has_all("berners", "lee"),
    ),
    EvalItem(
        36,
        "knowledge",
        "Which country spans the most total time zones when including its overseas territories? Reply with only the country name.",
        "France",
        _has_any("france"),
    ),
    # ------------------------------------------------------------------
    # 5. Science, physics, chemistry & CS theory (7)
    # ------------------------------------------------------------------
    EvalItem(
        37,
        "science",
        "Two resistors of 6 ohms and 3 ohms are connected in parallel. What is their equivalent resistance in ohms? Reply with only the number.",
        "2",
        _has_number("2"),
    ),
    EvalItem(
        38,
        "science",
        "What is the pH of a 0.001 M aqueous solution of HCl (a strong monoprotic acid) at 25 C? Reply with only the number.",
        "3",
        _has_number("3"),
    ),
    EvalItem(
        39,
        "science",
        "Write the complementary DNA strand (matching A-T and C-G) for the sequence `ATGCGA` in the 3'-to-5' direction. Reply with only the 6 letters.",
        "TACGCT",
        _has_any("tacgct"),
    ),
    EvalItem(
        40,
        "science",
        "What is the tight worst-case time complexity of building a binary heap from an unsorted array of n elements using Floyd's bottom-up heapify algorithm? Reply with only Big-O notation.",
        "O(n)",
        _has_any("o(n)"),
    ),
    EvalItem(
        41,
        "science",
        "In the TCP three-way handshake, what are the three flag stages sent in order? Reply in the format 'A, B, C'.",
        "SYN, SYN-ACK, ACK",
        _has_all("syn", "ack"),
    ),
    EvalItem(
        42,
        "science",
        "At constant temperature, if the volume of an ideal gas is cut in half, by what factor does its pressure change? Reply with only the number.",
        "2",
        _has_any("2", "double", "twice"),
    ),
    EvalItem(
        43,
        "science",
        "What is the chemical symbol for Tungsten? Reply with only the symbol.",
        "W",
        lambda s: re.search(r"\bw\b", _norm(s)) is not None,
    ),
    # ------------------------------------------------------------------
    # 6. Structured extraction, JSON & instruction following (7)
    # ------------------------------------------------------------------
    EvalItem(
        44,
        "structured",
        'Extract the person and city from "Dr. Elena Vance moved to Zurich in 2024" as a JSON object with keys "name" and "city". Output only valid JSON.',
        '{"name": "Elena Vance", "city": "Zurich"}',
        _check_json(lambda o: isinstance(o, dict) and "vance" in str(o.get("name", "")).lower() and "zurich" in str(o.get("city", "")).lower()),
        max_tokens=64,
    ),
    EvalItem(
        45,
        "structured",
        'Convert the CSV rows below into the total cost (qty * price summed):\nitem,qty,price\npen,3,2\nbook,2,15\neraser,4,1\nReply with only the integer total.',
        "40",
        _has_number("40"),
    ),
    EvalItem(
        46,
        "structured",
        "Reformat the date 'March 5, 2026' into ISO-8601 format (YYYY-MM-DD). Reply with only the formatted date.",
        "2026-03-05",
        _has_any("2026-03-05"),
    ),
    EvalItem(
        47,
        "structured",
        "Convert 68 degrees Fahrenheit to degrees Celsius. Reply with only the integer.",
        "20",
        _has_number("20"),
    ),
    EvalItem(
        48,
        "structured",
        "How many times does the letter 'r' appear in the word 'strawberry'? Reply with only the integer.",
        "3",
        _has_number("3"),
    ),
    EvalItem(
        49,
        "structured",
        "Return a JSON array of all prime numbers strictly between 10 and 20 in ascending order. Output only valid JSON.",
        "[11, 13, 17, 19]",
        _check_json(lambda o: o == [11, 13, 17, 19]),
        max_tokens=48,
    ),
    EvalItem(
        50,
        "structured",
        "Reverse the order of words in the sentence 'tpu sync streams experts fast'. Reply with only the reversed sentence.",
        "fast experts streams sync tpu",
        _has_any("fast experts streams sync tpu"),
    ),
]


CONCISE_THINKING_SYSTEM_PROMPT = (
    "Think very briefly, then output only the requested final answer."
)


def run_eval_suite(
    engine: Any,
    *,
    model_label: str,
    items: Optional[List[EvalItem]] = None,
    output_json: Optional[str] = None,
    reasoning_effort: float = 0.0,
    thinking_max_tokens: int = 1024,
    system_prompt: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run the 50-prompt correctness suite on a loaded SiphonEngine."""
    suite = items if items is not None else EVAL_SUITE_50
    engine.model.expert_pool.reset_telemetry()
    mxfp8_pool = getattr(engine.model, "mxfp8_pool", None)
    if mxfp8_pool is not None:
        mxfp8_pool.reset_telemetry()

    t_all0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    cat_stats: Dict[str, Dict[str, int]] = {}
    passed_total = 0
    total_prefill_toks = 0
    total_decode_toks = 0
    total_prefill_s = 0.0
    total_decode_s = 0.0

    use_think = reasoning_effort > 0.0
    eff_system_prompt = (
        (CONCISE_THINKING_SYSTEM_PROMPT if system_prompt is None else (system_prompt or None))
        if use_think
        else system_prompt
    )

    for item in suite:
        text, _, st = engine.generate(
            item.prompt,
            max_new_tokens=max(item.max_tokens, thinking_max_tokens) if use_think else item.max_tokens,
            temperature=0.0,
            use_chat_template=True,
            system_prompt=eff_system_prompt,
            reasoning_effort=reasoning_effort,
            strip_thinking=use_think,
        )
        ok = bool(item.check(text))
        if ok:
            passed_total += 1
        cs = cat_stats.setdefault(item.category, {"passed": 0, "total": 0})
        cs["total"] += 1
        if ok:
            cs["passed"] += 1

        total_prefill_toks += st.prompt_tokens
        total_decode_toks += st.generated_tokens
        total_prefill_s += st.prefill_s
        total_decode_s += st.decode_s

        rec = {
            "id": item.id,
            "category": item.category,
            "expected": item.expected_desc,
            "output": text.strip(),
            "passed": ok,
            "prompt_tokens": st.prompt_tokens,
            "generated_tokens": st.generated_tokens,
            "prefill_s": round(st.prefill_s, 3),
            "decode_s": round(st.decode_s, 3),
        }
        results.append(rec)
        if verbose:
            mark = "PASS" if ok else "FAIL"
            short_out = rec["output"].replace("\n", " ")[:90]
            print(
                f"[{model_label}] {item.id:02d}/{len(suite)} ({item.category:10s}) {mark} | "
                f"exp={item.expected_desc!r} | got={short_out!r}",
                flush=True,
            )
        if output_json and (item.id % 10 == 0 or item.id == len(suite)):
            from pathlib import Path
            Path(output_json).parent.mkdir(parents=True, exist_ok=True)
            with open(output_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model": model_label,
                        "passed": passed_total,
                        "completed": len(results),
                        "total": len(suite),
                        "by_category": cat_stats,
                        "results": results,
                    },
                    f,
                    indent=2,
                )

    elapsed_s = time.perf_counter() - t_all0
    telemetry_str = engine.model.expert_pool.telemetry.summary()
    if mxfp8_pool is not None:
        telemetry_str = f"nvfp4[{telemetry_str}] | mxfp8[{mxfp8_pool.telemetry.summary()}]"

    summary = {
        "model": model_label,
        "backend": engine.model.expert_pool.backend_name,
        "reasoning_effort": reasoning_effort,
        "passed": passed_total,
        "total": len(suite),
        "accuracy_pct": round(100.0 * passed_total / max(1, len(suite)), 1),
        "by_category": cat_stats,
        "elapsed_s": round(elapsed_s, 2),
        "total_prefill_tokens": total_prefill_toks,
        "total_decode_tokens": total_decode_toks,
        "avg_prefill_tok_s": round(total_prefill_toks / max(1e-6, total_prefill_s), 2),
        "avg_decode_tok_s": round(total_decode_toks / max(1e-6, total_decode_s), 2),
        "telemetry": telemetry_str,
        "results": results,
    }
    print(
        f"\n=== EVAL50 SUMMARY [{model_label}] ===\n"
        f"Score: {passed_total}/{len(suite)} ({summary['accuracy_pct']}%) in {elapsed_s:.1f}s | "
        f"decode={summary['avg_decode_tok_s']:.2f} tok/s | backend={summary['backend']}\n"
        f"Categories: "
        + ", ".join(f"{k}={v['passed']}/{v['total']}" for k, v in cat_stats.items())
        + f"\nTelemetry: {telemetry_str}\n",
        flush=True,
    )
    if output_json:
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary
