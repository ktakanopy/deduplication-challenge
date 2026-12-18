"""Merge judge labels, derive the gold file and the audit sheet, and check the split.

Bookkeeping only: every ``basis: judge`` label comes from the judge's label files in
``evaluation/data/judge/labels_*.tsv``; nothing here decides a label.
"""

from __future__ import annotations

import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

from .build import (
    DATA_DIR,
    JUDGE_DIR,
    JUDGE_REWRITES,
    PAIRS_DIR,
    REWRITE_REQUEST,
    SEED,
    UNLABELLED,
    read_jsonl,
    write_jsonl,
)
from .text import normalize_name

JUDGE_MODEL = "claude-opus-5-5"
JUDGE_PROMPT = PAIRS_DIR / "judge_prompt.md"
REWRITE_PROMPT = PAIRS_DIR / "rewrite_prompt.md"
PAIRS = DATA_DIR / "pairs.jsonl"
GOLD = DATA_DIR / "gold_file.jsonl"
AUDIT = DATA_DIR / "audit.csv"
AUDIT_RANDOM = 50
LABELS = ("match", "different", "unsure")
AUDIT_COLUMNS = [
    "pair_id",
    "source",
    "reason",
    "entry_name",
    "entry_brand",
    "entry_category",
    "candidate_id",
    "candidate_name",
    "candidate_brand",
    "candidate_category",
    "judge_label",
    "rationale",
    "human_label",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_tsv(path: Path) -> list[list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.split("\t") for line in lines[1:] if line.strip()]


# --- judge-written rewrites -------------------------------------------------


def import_rewrites() -> None:
    """Turn the judge's ``rewrites_*.tsv`` into ``judge_rewrites.jsonl`` with provenance."""
    request = {int(r[0]): {"style": r[1], "name": r[2]} for r in _read_tsv(REWRITE_REQUEST)}
    written: dict[int, str] = {}
    for path in sorted(JUDGE_DIR.glob("rewrites_*.tsv")):
        for pid, name in _read_tsv(path):
            pid_int = int(pid)
            if pid_int in written:
                raise SystemExit(f"duplicate rewrite for product {pid} in {path.name}")
            written[pid_int] = name.strip()
    missing = sorted(set(request) - set(written))
    extra = sorted(set(written) - set(request))
    same = [
        pid for pid, name in written.items() if name.casefold() == request[pid]["name"].casefold()
    ]
    if missing or extra or same:
        raise SystemExit(f"rewrites: missing={missing} extra={extra} unchanged={same}")
    digest = sha256(REWRITE_PROMPT)
    rows = [
        {
            "product_id": pid,
            "style": request[pid]["style"],
            "original_name": request[pid]["name"],
            "name": written[pid],
            "judge_model": JUDGE_MODEL,
            "prompt_sha256": digest,
        }
        for pid in sorted(written)
    ]
    write_jsonl(JUDGE_REWRITES, rows)
    print(f"wrote {len(rows)} judge rewrites to {JUDGE_REWRITES.name}; rerun `build` to use them")


# --- labels ------------------------------------------------------------------


def load_judge_labels() -> dict[str, tuple[str, str]]:
    labels: dict[str, tuple[str, str]] = {}
    for path in sorted(JUDGE_DIR.glob("labels_*.tsv")):
        for parts in _read_tsv(path):
            if len(parts) != 3:
                raise SystemExit(f"{path.name}: malformed line {parts}")
            pair_id, label, rationale = parts
            if label not in LABELS or not rationale.strip():
                raise SystemExit(f"{path.name}: bad label or empty rationale for {pair_id}")
            if pair_id in labels:
                raise SystemExit(f"{path.name}: duplicate label for {pair_id}")
            labels[pair_id] = (label, rationale.strip())
    return labels


def load_human_labels() -> dict[str, str]:
    if not AUDIT.exists():
        return {}
    with AUDIT.open(encoding="utf-8", newline="") as handle:
        human = {}
        for row in csv.DictReader(handle):
            value = (row.get("human_label") or "").strip().lower()
            if value:
                if value not in LABELS:
                    raise SystemExit(f"audit.csv: {row['pair_id']} has human_label {value!r}")
                human[row["pair_id"]] = value
    return human


def merge_labels(rows: list[dict], judge: dict, human: dict) -> list[dict]:
    digest = sha256(JUDGE_PROMPT)
    judged_ids = {r["pair_id"] for r in rows if r["basis"] == "judge"}
    unknown = sorted(set(judge) - judged_ids)
    missing = sorted(judged_ids - set(judge))
    if unknown or missing:
        raise SystemExit(
            f"labels: {len(missing)} judge pairs unlabelled {missing[:5]}, "
            f"{len(unknown)} labels for unknown pairs {unknown[:5]}"
        )
    for row in rows:
        if row["basis"] == "judge":
            label, rationale = judge[row["pair_id"]]
            row.update(
                label=label,
                rationale=rationale,
                judge_label=label,
                judge_model=JUDGE_MODEL,
                prompt_sha256=digest,
            )
        if row["pair_id"] in human:
            row.update(
                label=human[row["pair_id"]], human_label=human[row["pair_id"]], human_verified=True
            )
    return rows


# --- gold file ---------------------------------------------------------------


def name_relation(entry_name: str, product_name: str) -> str:
    if entry_name == product_name:
        return "raw_equal"
    if normalize_name(entry_name) == normalize_name(product_name):
        return "normalized_equal"
    return "different"


def mark_file_cross_split(rows: list[dict], gold: list[dict]) -> None:
    """A file row is cross-split when its entry's true product sits in another split."""
    expected_split = {g["entry_index"]: g["split"] for g in gold}
    for row in rows:
        if row["source"] == "file":
            true_split = expected_split[row["entry_index"]]
            row["cross_split"] = true_split is not None and true_split != row["split"]


def derive_gold(rows: list[dict]) -> list[dict]:
    by_entry: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        if row["source"] == "file":
            by_entry[row["entry_index"]].append(row)
    gold = []
    for index in sorted(by_entry):
        pairs = by_entry[index]
        entry = pairs[0]["entry"]
        matches = [p for p in pairs if p["label"] == "match"]
        unsure = [p for p in pairs if p["label"] == "unsure"]
        notes = []
        if len(matches) == 1:
            deciding = matches[0]
            expected = deciding["candidate"]["product_id"]
            relation = name_relation(entry["name"], deciding["candidate"]["name"])
            if deciding["human_verified"]:
                basis = "human"
            elif relation != "different":
                basis = "exact_name"
            else:
                basis = "judge"
            split = deciding["split"]
            match_pair = deciding["pair_id"]
        else:
            expected, relation, match_pair, split = None, None, None, None
            basis = "human" if all(p["human_verified"] for p in pairs) else "judge"
            if len(matches) > 1:
                notes.append(
                    "several candidates labelled match: " + ", ".join(p["pair_id"] for p in matches)
                )
        if unsure:
            notes.append("unsure: " + ", ".join(p["pair_id"] for p in unsure))
        if expected is None:
            normalized = [
                p
                for p in pairs
                if name_relation(entry["name"], p["candidate"]["name"]) != "different"
            ]
            if normalized:
                notes.append("name-equal candidate not labelled match: " + normalized[0]["pair_id"])
        gold.append(
            {
                "entry_index": index,
                **entry,
                "expected_product_id": expected,
                "basis": basis,
                "name_relation": relation,
                "match_pair_id": match_pair,
                "split": split,
                "notes": notes,
            }
        )
    return gold


# --- audit sheet ---------------------------------------------------------------


def select_audit(rows: list[dict]) -> list[tuple[dict, str]]:
    judged = sorted((r for r in rows if r["basis"] == "judge"), key=lambda r: r["pair_id"])
    picked: dict[str, str] = {}
    for r in judged:
        if r["judge_label"] == "unsure":
            picked[r["pair_id"]] = "unsure"
        elif (
            r["source"] == "file"
            and r["judge_label"] == "match"
            and name_relation(r["entry"]["name"], r["candidate"]["name"]) == "different"
        ):
            picked[r["pair_id"]] = "file match, names differ after normalization"
        elif r["source"] == "catalog_neighbor" and r["judge_label"] == "match":
            picked[r["pair_id"]] = "catalog neighbour judged match"
    rest = [r for r in judged if r["pair_id"] not in picked]
    for r in random.Random(f"{SEED}-audit").sample(rest, min(AUDIT_RANDOM, len(rest))):
        picked[r["pair_id"]] = "random sample"
    by_id = {r["pair_id"]: r for r in judged}
    return [(by_id[pid], picked[pid]) for pid in sorted(picked)]


def write_audit(selection: list[tuple[dict, str]], human: dict[str, str]) -> None:
    with AUDIT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row, reason in selection:
            e, c = row["entry"], row["candidate"]
            writer.writerow(
                {
                    "pair_id": row["pair_id"],
                    "source": row["source"],
                    "reason": reason,
                    "entry_name": e["name"],
                    "entry_brand": e["brand"] or "",
                    "entry_category": e["category"] or "",
                    "candidate_id": c["product_id"],
                    "candidate_name": c["name"],
                    "candidate_brand": c["brand"] or "",
                    "candidate_category": c["category"] or "",
                    "judge_label": row["judge_label"],
                    "rationale": row["rationale"],
                    "human_label": human.get(row["pair_id"], ""),
                }
            )


# --- checks --------------------------------------------------------------------


def check(rows: list[dict], gold: list[dict]) -> None:
    from .build import assign_splits
    from .candidates import load_catalog, load_entries

    splits = assign_splits(load_catalog())
    entries = load_entries()
    ids = [r["pair_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate pair ids"

    seen: dict[int, set[str]] = defaultdict(set)
    for r in rows:
        assert r["group"] == r["candidate"]["product_id"], r["pair_id"]
        assert r["split"] == splits[r["group"]], f"split mismatch {r['pair_id']}"
        seen[r["group"]].add(r["split"])
        if r["source"] == "synthetic":
            assert r["split"] != "test", f"synthetic row in test: {r['pair_id']}"
            seen[r["source_product_id"]].add(r["split"])
            assert splits[r["source_product_id"]] != "test", r["pair_id"]
        if r["label"] == "match":
            # a positive is grouped by its true product, which is the candidate
            assert r["group"] == r["candidate"]["product_id"]
        assert r["label"] in LABELS, f"unlabelled {r['pair_id']}"
        if r["basis"] == "judge":
            assert r["rationale"] and r["judge_model"] and r["prompt_sha256"], r["pair_id"]
    leaks = {pid: s for pid, s in seen.items() if len(s) > 1}
    assert not leaks, f"split leakage: {sorted(leaks.items())[:5]}"

    file_entries = {r["entry_index"] for r in rows if r["source"] == "file"}
    assert file_entries == set(range(len(entries))), "file pairs do not cover every entry"
    assert [g["entry_index"] for g in gold] == list(range(len(entries))), (
        "gold does not cover every entry"
    )


def summary(rows: list[dict], gold: list[dict], audit_size: int | None = None) -> None:
    def table(title, counter):
        print(f"\n{title}")
        for key, value in sorted(counter.items(), key=lambda kv: str(kv[0])):
            print(f"  {key}: {value}")

    table("pairs by source", Counter(r["source"] for r in rows))
    table("pairs by source and label", Counter((r["source"], r["label"]) for r in rows))
    table("pairs by source and basis", Counter((r["source"], r["basis"]) for r in rows))
    table("pairs by source and split", Counter((r["source"], r["split"]) for r in rows))
    table("pairs by split and label", Counter((r["split"], r["label"]) for r in rows))
    table("cross-split rows by source", Counter(r["source"] for r in rows if r.get("cross_split")))
    table("gold by basis", Counter(g["basis"] for g in gold))
    table("gold by name relation", Counter(g["name_relation"] for g in gold))
    print(
        f"\ngold entries without a product: {sum(g['expected_product_id'] is None for g in gold)}"
    )
    flagged = [g for g in gold if g["notes"]]
    for g in flagged:
        print(f"  note entry {g['entry_index']}: {g['notes']}")
    if audit_size is not None:
        print(f"audit sheet rows: {audit_size}")
    print("checks passed: labels complete, gold covers every entry, no split leakage")


def finalize(quiet: bool = False) -> tuple[list[dict], list[dict], list[tuple[dict, str]]]:
    rows = read_jsonl(UNLABELLED)
    human = load_human_labels()
    rows = merge_labels(rows, load_judge_labels(), human)
    gold = derive_gold(rows)
    mark_file_cross_split(rows, gold)
    check(rows, gold)
    selection = select_audit(rows)
    write_jsonl(PAIRS, rows)
    write_jsonl(GOLD, gold)
    write_audit(selection, human)
    if not quiet:
        summary(rows, gold, len(selection))
    return rows, gold, selection


def apply_audit() -> None:
    """Merge the filled ``human_label`` column and report judge-to-human agreement."""
    rows, gold, selection = finalize(quiet=True)
    audited = [r for r, _ in selection if r["human_verified"]]
    if not audited:
        print(
            f"no human labels in {AUDIT.name} yet: fill the human_label column "
            f"(match, different or unsure) and rerun"
        )
        return
    agree = sum(r["judge_label"] == r["human_label"] for r in audited)
    print(f"human-verified pairs: {len(audited)} of {len(selection)} on the sheet")
    print(f"judge-to-human agreement: {agree}/{len(audited)} = {agree / len(audited):.1%}")
    confusion = Counter((r["judge_label"], r["human_label"]) for r in audited)
    print("judge -> human:")
    for (j, h), n in sorted(confusion.items()):
        print(f"  {j} -> {h}: {n}")
    for reason in sorted({reason for _, reason in selection}):
        group = [r for r, why in selection if why == reason and r["human_verified"]]
        if group:
            ok = sum(r["judge_label"] == r["human_label"] for r in group)
            print(f"  [{reason}] {ok}/{len(group)} agree")
    print(f"gold rows now basis human: {sum(g['basis'] == 'human' for g in gold)}")


def validate_outputs() -> None:
    rows = read_jsonl(PAIRS)
    gold = read_jsonl(GOLD)
    check(rows, gold)
    with AUDIT.open(encoding="utf-8", newline="") as handle:
        audit_size = sum(1 for _ in csv.DictReader(handle))
    summary(rows, gold, audit_size)
