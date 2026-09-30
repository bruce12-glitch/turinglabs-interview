#!/usr/bin/env python3
"""Generate and validate synthetic question/answer pairs.

 python generate_qa.py list
 python generate_qa.py generate --per-template 10 --out qa_pairs.jsonl
 python generate_qa.py generate --per-template 50 --format csv --out qa_pairs.csv
 python generate_qa.py validate --path qa_pairs.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from typing import Dict, List, Sequence, TextIO

from qa_templates import TEMPLATES, TEMPLATE_INDEX, Template, validate_definitions

Pair = Dict[str, object]

SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,!?;:])")
PLACEHOLDER = re.compile(r"[{}]")


# --------------------------------------------------------------------------
# text helpers
# --------------------------------------------------------------------------
def tidy(text: str, normalize_punctuation: bool = False) -> str:
    text = " ".join(text.split())
    if normalize_punctuation:
        text = SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return text


def capitalize_first(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


# --------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------
def build_pair(
    template: Template,
    rng: random.Random,
    *,
    confirm: bool,
    normalize_punctuation: bool,
) -> Pair:
    record = dict(rng.choice(template.records))
    truth = record[template.truth_slot]
    if confirm:
        guess = truth
    else:
        candidates = [value for value in template.pool if value != truth]
        if not candidates:
            raise ValueError(f"{template.key}: no distractor available for {truth!r}")
        guess = rng.choice(candidates)
    record[template.guess_slot] = guess
    question = tidy(template.question.format(**record), normalize_punctuation)
    answer = capitalize_first(tidy(template.answer.format(**record), normalize_punctuation))
    return {
        "id": "",
        "template": template.key,
        "mode": "confirm" if confirm else "correct",
        "question": question,
        "answer": answer,
        "guess_value": guess,
        "truth_value": truth,
        "slots": record,
    }


def generate(
    template: Template,
    count: int,
    rng: random.Random,
    *,
    confirm: bool,
    normalize_punctuation: bool,
    start_index: int = 1,
) -> List[Pair]:
    pairs: List[Pair] = []
    seen = set()
    attempts = 0
    limit = max(500, count * 200)
    while len(pairs) < count and attempts < limit:
        attempts += 1
        pair = build_pair(
            template, rng,
            confirm=confirm,
            normalize_punctuation=normalize_punctuation,
        )
        question = pair["question"]
        if question in seen:
            continue
        seen.add(question)
        pair["id"] = f"qa-{start_index + len(pairs):05d}"
        pairs.append(pair)
    if len(pairs) < count:
        raise RuntimeError(
            f"{template.key}: only {len(pairs)} unique pairs out of {count} requested"
        )
    return pairs


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
def validate_pairs(pairs: Sequence[Pair], *, strict: bool = True) -> List[str]:
    problems: List[str] = []
    seen_questions = set()
    for pair in pairs:
        pid = pair.get("id", "?")
        question = str(pair.get("question", ""))
        answer = str(pair.get("answer", ""))
        for label, text in (("question", question), ("answer", answer)):
            if not text.strip():
                problems.append(f"{pid}: empty {label}")
            if PLACEHOLDER.search(text):
                problems.append(f"{pid}: unfilled placeholder in {label}: {text!r}")
            if "  " in text:
                problems.append(f"{pid}: double space in {label}")
        if question and question in seen_questions:
            problems.append(f"{pid}: duplicate question: {question}")
        seen_questions.add(question)
        if question and question == answer:
            problems.append(f"{pid}: question and answer are identical")
        if answer and not answer[0].isupper():
            problems.append(f"{pid}: answer does not start with a capital letter")
        if strict and pair.get("mode") == "correct":
            if pair.get("guess_value") == pair.get("truth_value"):
                problems.append(f"{pid}: guess is identical to the truth in 'correct' mode")
    return problems


# --------------------------------------------------------------------------
# io
# --------------------------------------------------------------------------
def write_pairs(pairs: Sequence[Pair], out: str, fmt: str) -> None:
    handle: TextIO
    own_handle = out != "-"
    handle = open(out, "w", encoding="utf-8", newline="") if own_handle else sys.stdout
    try:
        if fmt == "jsonl":
            for pair in pairs:
                handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
        elif fmt == "json":
            json.dump(list(pairs), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        elif fmt == "csv":
            fields = ["id", "template", "mode", "question", "answer",
                      "guess_value", "truth_value", "slots"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for pair in pairs:
                row = dict(pair)
                row["slots"] = json.dumps(row["slots"], ensure_ascii=False)
                writer.writerow(row)
        else:
            raise ValueError(f"unknown format: {fmt}")
    finally:
        if own_handle:
            handle.close()


def read_pairs(path: str) -> List[Pair]:
    handle: TextIO
    own_handle = path != "-"
    handle = open(path, "r", encoding="utf-8") if own_handle else sys.stdin
    try:
        text = handle.read()
    finally:
        if own_handle:
            handle.close()
    stripped = text.lstrip()
    if stripped.startswith("["):
        return json.loads(text)
    pairs = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            pairs.append(json.loads(line))
    return pairs


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
def resolve_templates(names: Sequence[str] | None) -> List[Template]:
    if not names:
        return list(TEMPLATES)
    unknown = [n for n in names if n not in TEMPLATE_INDEX]
    if unknown:
        raise SystemExit(f"unknown template(s): {', '.join(unknown)}")
    return [TEMPLATE_INDEX[n] for n in names]


def cmd_generate(args: argparse.Namespace) -> int:
    validate_definitions()
    rng = random.Random(args.seed)
    templates = resolve_templates(args.templates)
    pairs: List[Pair] = []
    index = 1
    for template in templates:
        batch = generate(
            template,
            args.per_template,
            rng,
            confirm=args.confirm,
            normalize_punctuation=args.normalize_punctuation,
            start_index=index,
        )
        pairs.extend(batch)
        index += len(batch)
    write_pairs(pairs, args.out, args.format)
    print(f"wrote {len(pairs)} pairs "
          f"({len(templates)} templates x {args.per_template}) -> "
          f"{'stdout' if args.out == '-' else args.out}", file=sys.stderr)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    validate_definitions()
    pairs = read_pairs(args.path)
    problems = validate_pairs(pairs, strict=not args.lenient)
    if problems:
        for problem in problems:
            print(f"ERROR {problem}", file=sys.stderr)
        print(f"{len(problems)} problem(s) in {len(pairs)} pairs", file=sys.stderr)
        return 1
    print(f"ok: {len(pairs)} pairs passed all checks")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    validate_definitions()
    rng = random.Random(args.seed)
    for template in TEMPLATES:
        print(f"{template.key:28s} records={len(template.records):3d} "
              f"pool={len(template.pool):3d} {template.description}")
        if args.show_example:
            pair = build_pair(template, rng,
                              confirm=args.confirm,
                              normalize_punctuation=args.normalize_punctuation)
            print(f" Q: {pair['question']}")
            print(f" A: {pair['answer']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate question/answer pairs")
    gen.add_argument("--per-template", type=int, default=10,
                     help="pairs per template (default: 10)")
    gen.add_argument("--templates", nargs="*", default=None,
                     help="template keys (default: all)")
    gen.add_argument("--out", default="-", help="output path, '-' for stdout")
    gen.add_argument("--format", choices=("jsonl", "json", "csv"), default="jsonl")
    gen.add_argument("--seed", type=int, default=13)
    gen.add_argument("--confirm", action="store_true",
                     help="let the question guess the correct value")
    gen.add_argument("--normalize-punctuation", action="store_true",
                     help="drop the space before . ? , ! ; :")
    gen.set_defaults(func=cmd_generate)
    val = sub.add_parser("validate", help="check a generated dataset")
    val.add_argument("--path", default="-", help="json/jsonl path, '-' for stdin")
    val.add_argument("--lenient", action="store_true",
                     help="allow the guess to equal the truth")
    val.set_defaults(func=cmd_validate)
    lst = sub.add_parser("list", help="list templates")
    lst.add_argument("--show-example", action="store_true")
    lst.add_argument("--seed", type=int, default=13)
    lst.add_argument("--confirm", action="store_true")
    lst.add_argument("--normalize-punctuation", action="store_true")
    lst.set_defaults(func=cmd_list)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    raise SystemExit(args.func(args))
