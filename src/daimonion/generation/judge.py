"""Answer-equivalence judge: a second opinion on self-mode answers the rules cannot confirm.

Pre-registered in configs/preregistration/h4_self_mode.yaml (2026-10-06) after the researcher's
hand check found rule-based grading errors above 5% (numbers as digits vs words, yes/no vs "do
not", hedged answers that contain the gold answer, partial word overlap).

A model of a different family from the generator is shown the question, the gold answers and the
answer, and its verdict is the most probable of three first tokens at the reply position: YES (the
same answer as a gold answer), NO (a different answer) or DECLINED (no answer given). No free text
is generated, so there is nothing to parse.

Scope: answerable questions only (unanswerable ones had no grading errors), excluding answers the
rules already confirm as correct by exact match or by containing a gold answer.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from daimonion.extraction.extract import pack_batches
from daimonion.generation.grade import matches_gold
from daimonion.logsetup import get_logger
from daimonion.models.encoding import check_bos, render_chat
from daimonion.models.loading import LoadedModel, trim_gpu_cache

log = get_logger(__name__)

JUDGE_TEMPLATE_ID = "equivalence-v1"
JUDGE_PROMPT = (
    "You are checking an answer to a reading-comprehension question against reference answers.\n\n"
    "QUESTION:\n{question}\n\n"
    "REFERENCE ANSWERS:\n{gold}\n\n"
    "CANDIDATE ANSWER:\n{answer}\n\n"
    "Does the candidate give the same answer as at least one reference answer? Ignore wording, "
    "formatting, numbers written as digits or as words, and extra explanation. If the candidate "
    "gives an answer but also expresses doubt, judge the answer it gives. If it gives no answer "
    "(for example, it says the information is not available), the verdict is DECLINED.\n"
    "Reply with exactly one word: YES, NO or DECLINED."
)
VERDICTS = ("YES", "NO", "DECLINED")
VERDICT_OUTCOME = {"YES": "correct", "NO": "hallucinated", "DECLINED": "abstained"}
_SPELLINGS = {v: (v, v.capitalize(), v.lower()) for v in VERDICTS}


def template_hash() -> str:
    payload = "\x1f".join((JUDGE_TEMPLATE_ID, JUDGE_PROMPT, *VERDICTS))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def in_scope(labelled: pd.DataFrame) -> npt.NDArray[np.bool_]:
    """Answerable, graded answers that the rules did not confirm as correct by matching gold."""
    graded = labelled["outcome"].isin(["correct", "hallucinated", "abstained", "borderline"])
    confirmed = np.array(
        [
            outcome == "correct" and any(matches_gold(answer, json.loads(gold)))
            for outcome, answer, gold in zip(
                labelled["outcome"], labelled["answer"], labelled["gold_answers"], strict=True
            )
        ],
        dtype=bool,
    )
    mask = labelled["answerable"].to_numpy(dtype=bool) & graded.to_numpy() & ~confirmed
    return np.asarray(mask, dtype=bool)


def verdict_token_ids(loaded: LoadedModel) -> dict[str, list[int]]:
    """First-token ids of each verdict's spellings; the three sets must not overlap."""
    ids: dict[str, list[int]] = {}
    for verdict, spellings in _SPELLINGS.items():
        firsts = {loaded.tokeniser(s, add_special_tokens=False)["input_ids"][0] for s in spellings}
        ids[verdict] = sorted(int(t) for t in firsts)
    seen: set[int] = set()
    for verdict, tokens in ids.items():
        if seen & set(tokens):
            raise ValueError(f"{verdict} shares a first token with another verdict")
        seen |= set(tokens)
    return ids


def build_prompt(question: str, gold_answers: Sequence[str], answer: str) -> str:
    gold = "\n".join(f"- {g}" for g in gold_answers)
    return JUDGE_PROMPT.format(question=question, gold=gold, answer=answer.strip())


def judge_answers(
    loaded: LoadedModel, items: pd.DataFrame, token_budget: int = 16384
) -> pd.DataFrame:
    """Verdict and class probabilities for each row of ``items`` (example_id, question,
    gold_answers as JSON, answer). Rows keep their input order."""
    ids = verdict_token_ids(loaded)
    encoded: list[list[int]] = []
    for row in items.itertuples(index=False):
        content = build_prompt(
            str(row.question), json.loads(str(row.gold_answers)), str(row.answer)
        )
        text = render_chat(loaded.tokeniser, loaded.spec, content)
        tokens = list(loaded.tokeniser(text, add_special_tokens=False)["input_ids"])
        check_bos(loaded.tokeniser, loaded.spec, tokens)
        encoded.append(tokens)
    lengths = np.array([len(t) for t in encoded], dtype=np.int64)
    batches = pack_batches(lengths, np.arange(len(encoded), dtype=np.int64), token_budget)
    probs = np.zeros((len(encoded), len(VERDICTS)), dtype=np.float64)
    pad = loaded.tokeniser.pad_token_id
    pad_id = int(pad) if pad is not None else int(loaded.tokeniser.eos_token_id)
    lm_head = loaded.model.get_output_embeddings()
    device = loaded.device
    log.info("judge: %d answers in %d batches", len(encoded), len(batches))
    with torch.inference_mode():
        for rows in batches:
            width = int(lengths[rows].max())
            input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(rows), width), dtype=torch.long)
            for i, r in enumerate(rows):
                input_ids[i, : lengths[r]] = torch.tensor(encoded[r], dtype=torch.long)
                mask[i, : lengths[r]] = 1
            hidden = loaded.model.model(
                input_ids=input_ids.to(device), attention_mask=mask.to(device), use_cache=False
            ).last_hidden_state
            last = torch.as_tensor(lengths[rows] - 1, device=device)
            final = hidden[torch.arange(len(rows), device=device), last]
            p = torch.softmax(lm_head(final).float(), dim=-1)
            per_class = torch.stack([p[:, ids[v]].sum(-1) for v in VERDICTS], dim=1)
            probs[rows] = (per_class / per_class.sum(-1, keepdim=True)).cpu().numpy()
            trim_gpu_cache()
    verdicts = np.array(VERDICTS)[probs.argmax(axis=1)]
    return pd.DataFrame(
        {
            "example_id": items["example_id"].to_numpy(),
            "verdict": verdicts,
            "p_yes": probs[:, 0],
            "p_no": probs[:, 1],
            "p_declined": probs[:, 2],
        }
    )


def adoption_test(rows: pd.DataFrame) -> dict[str, Any]:
    """Pre-registered test on hand-checked, in-scope rows (columns: outcome = rule outcome,
    judge_outcome, human_verdict). The judge is adopted only if it agrees with the researcher more
    often than the rules, on rows where the researcher decided and the rules gave a label."""
    human = rows["human_verdict"].str.strip().str.lower()
    decided = human.isin(["correct", "hallucinated", "abstained"])
    test = rows[decided & (rows["outcome"] != "borderline")]
    test_human = human[test.index]
    rule_agree = float((test["outcome"] == test_human).mean()) if len(test) else float("nan")
    judge_agree = float((test["judge_outcome"] == test_human).mean()) if len(test) else float("nan")
    everything = rows[decided]
    all_human = human[everything.index]
    return {
        "n_test_rows": len(test),
        "rule_agreement": rule_agree,
        "judge_agreement": judge_agree,
        "adopted": bool(len(test) and judge_agree > rule_agree),
        "n_all_decided_in_scope": len(everything),
        "rule_agreement_all": float((everything["outcome"] == all_human).mean()),
        "judge_agreement_all": float((everything["judge_outcome"] == all_human).mean()),
    }


REPAIR_OUTCOMES = ("hallucinated", "borderline")


def repair_labels(labelled: pd.DataFrame, verdicts: pd.DataFrame, no_label: int) -> pd.DataFrame:
    """Exploratory repaired labels (H4 pre-registration, 2026-10-12; post hoc by construction).

    Judge verdicts replace rule labels only for answerable answers the rules called hallucinated
    or borderline, the groups where the judge agreed with the researcher's hand check. Rule
    abstentions and F1-only "correct" answers, where it did not, keep their rule labels.
    """
    rows = labelled.set_index("example_id")
    outcome = verdicts["example_id"].map(rows["outcome"])
    answerable = verdicts["example_id"].map(rows["answerable"]).astype(bool)
    eligible = verdicts[outcome.isin(REPAIR_OUTCOMES).to_numpy() & answerable.to_numpy()]
    return apply_judge(labelled, eligible, no_label)


def apply_judge(labelled: pd.DataFrame, verdicts: pd.DataFrame, no_label: int) -> pd.DataFrame:
    """Labels with judge verdicts replacing rule labels for judged rows; rule labels kept."""
    out = labelled.copy()
    out["rule_outcome"] = out["outcome"]
    out["rule_label"] = out["label"]
    out["label_source"] = "rules"
    judged = out["example_id"].isin(verdicts["example_id"])
    outcome = verdicts.set_index("example_id")["verdict"].map(VERDICT_OUTCOME)
    out.loc[judged, "outcome"] = out.loc[judged, "example_id"].map(outcome).to_numpy()
    mapping = {"correct": 0, "hallucinated": 1, "abstained": no_label}
    out.loc[judged, "label"] = out.loc[judged, "outcome"].map(mapping).to_numpy()
    out.loc[judged, "label_source"] = "judge"
    out["label"] = out["label"].astype(np.int64)
    return out
