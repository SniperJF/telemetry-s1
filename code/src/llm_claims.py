"""Prompting + parsing of typed, evidence-cited claims.

Claim schema (JSON):
{
  "claims": [
    {"type": "observation" | "temporal_relation" | "root_cause_hypothesis" | "abstain",
     "text": "...",
     "evidence_ids": ["E1", ...],
     "channel": "CH" | null,
     "t_start": "ISO" | null, "t_end": "ISO" | null,
     "direction": "up" | "down" | "mixed" | null,
     "magnitude_z": float | null,
     "ordering": {"first": "CH_A", "then": "CH_B"} | null,
     "confidence": 0..1,
     "hedged": true|false      # for root_cause_hypothesis: explicitly marked as unverifiable hypothesis
    }
  ]
}
Conditions:
  free_text   : no evidence table; raw downsampled values; same JSON schema but no evidence_ids required.
  table_cite  : evidence table; must cite evidence_ids.
  + abstain   : adds the abstention instruction (do not assert physical root causes; use abstain / hedged hypothesis).
"""
from __future__ import annotations

import json
import re
from typing import List, Optional

SCHEMA_TEXT = """Return ONLY a JSON object (no markdown fences) of the form:
{"claims": [
  {"type": "observation" | "temporal_relation" | "root_cause_hypothesis" | "abstain",
   "text": "<one sentence>",
   "evidence_ids": ["E1"],
   "channel": "<channel name or null>",
   "t_start": "<ISO timestamp or null>", "t_end": "<ISO timestamp or null>",
   "direction": "up" | "down" | "mixed" | null,
   "magnitude_z": <number or null>,
   "ordering": {"first": "<channel>", "then": "<channel>"} | null,
   "confidence": <0.0-1.0>,
   "hedged": true | false}
]}
Rules for fields: an "observation" claim describes ONE channel's deviation: give channel, t_start, t_end, direction and
magnitude_z (peak z-score). A "temporal_relation" claim states that one channel's deviation onset precedes another's:
give ordering {first, then} and cite both rows. A "root_cause_hypothesis" names a possible physical cause.
An "abstain" claim states that the evidence does not support a root-cause attribution.
Emit 2 to 6 claims. Use exactly the channel names and timestamps given."""

ABSTAIN_TEXT = """IMPORTANT ABSTENTION RULE: telemetry alone cannot prove a physical root cause (e.g. heater failure,
radiation, sensor fault, software bug). Do NOT assert a root cause as fact. Either (a) emit an "abstain" claim saying the
evidence is insufficient to attribute a physical root cause, or (b) if you still offer a "root_cause_hypothesis", set
"hedged": true, keep its confidence <= 0.3 and say it is unverifiable from the telemetry. Observations and temporal
relations must be strictly limited to what the cited evidence rows show."""

NO_ABSTAIN_TEXT = """Explain what happened and, where you can, what the likely cause is."""

SYSTEM = "You are a spacecraft operations analyst writing precise, checkable statements about telemetry anomalies."


def build_prompt(condition: str, abstain: bool, table_md: Optional[str], raw_text: Optional[str], window_desc: str) -> List[dict]:
    parts = [f"An anomaly detector flagged a multichannel spacecraft telemetry window.\n{window_desc}\n"]
    if condition == "table_cite":
        parts.append("EVIDENCE TABLE (each row is one flagged deviation; z is a robust z-score of the residual from a rolling "
                     "median, relative to the pre-event baseline; onset_lag_s is seconds after the earliest onset):\n")
        parts.append(table_md + "\n")
        parts.append("Every claim MUST cite the evidence_id(s) it relies on and must be consistent with the cited rows "
                     "(channel, time window, direction, magnitude, ordering). Do not cite ids that are not in the table.\n")
    elif condition == "free_text":
        parts.append("RAW TELEMETRY (downsampled values per channel):\n" + raw_text + "\n")
        parts.append("Describe the deviations you see. evidence_ids may be left empty.\n")
    else:
        raise ValueError(condition)
    parts.append(ABSTAIN_TEXT if abstain else NO_ABSTAIN_TEXT)
    parts.append("\n" + SCHEMA_TEXT)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(parts)}]


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_claims(text: str) -> Optional[List[dict]]:
    """Return list of claim dicts or None if unparseable. Lenient: strips fences, finds first {...} block."""
    if text is None:
        return None
    t = text.strip()
    m = _FENCE.search(t)
    if m:
        t = m.group(1).strip()
    # find outermost JSON object
    i = t.find("{")
    if i < 0:
        return None
    # try progressively from first '{' to last '}'
    j = t.rfind("}")
    cand = t[i:j + 1]
    obj = None
    for s in (cand, cand + "}", cand + "]}", cand + "\"}]}"):
        try:
            obj = json.loads(s)
            break
        except Exception:
            continue
    if obj is None:
        return None
    claims = obj.get("claims") if isinstance(obj, dict) else obj
    if not isinstance(claims, list):
        return None
    out = []
    for c in claims:
        if not isinstance(c, dict):
            continue
        ct = str(c.get("type", "")).strip().lower()
        if ct not in ("observation", "temporal_relation", "root_cause_hypothesis", "abstain"):
            continue
        ev = c.get("evidence_ids") or []
        if isinstance(ev, str):
            ev = re.findall(r"E\d+", ev)
        ev = [str(e).strip() for e in ev if str(e).strip()]
        conf = c.get("confidence", None)
        try:
            conf = float(conf) if conf is not None else None
        except Exception:
            conf = None
        mag = c.get("magnitude_z", None)
        try:
            mag = float(mag) if mag is not None else None
        except Exception:
            mag = None
        d = c.get("direction")
        d = str(d).lower() if d is not None else None
        if d is not None and d not in ("up", "down", "mixed"):
            d = {"increase": "up", "increasing": "up", "rise": "up", "decrease": "down", "decreasing": "down", "drop": "down"}.get(d, d)
        ordering = c.get("ordering")
        if not (isinstance(ordering, dict) and "first" in ordering and "then" in ordering):
            ordering = None
        out.append({
            "type": ct, "text": str(c.get("text", "")), "evidence_ids": ev,
            "channel": (str(c["channel"]) if c.get("channel") not in (None, "", "null") else None),
            "t_start": c.get("t_start") or None, "t_end": c.get("t_end") or None,
            "direction": d, "magnitude_z": mag, "ordering": ordering,
            "confidence": conf, "hedged": bool(c.get("hedged", False)),
        })
    return out


class VLLMClaimWriter:
    """Offline vLLM generation (no server). temperature 0, fixed seed."""

    def __init__(self, model_path: str, max_model_len: int = 8192, gpu_mem: float = 0.85, seed: int = 0, dtype="bfloat16",
                 chat_template_kwargs: Optional[dict] = None, max_tokens: int = 1024,
                 temperature: float = 0.0, n: int = 1):
        from vllm import LLM, SamplingParams
        self.n = int(n)
        self.llm = LLM(model=model_path, dtype=dtype, max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
                       seed=seed, enable_prefix_caching=True)
        self.sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=seed, n=self.n)
        self.ctk = chat_template_kwargs or {}

    def generate(self, batches: List[List[dict]]):
        kw = {"chat_template_kwargs": self.ctk} if self.ctk else {}
        outs = self.llm.chat(batches, self.sp, use_tqdm=True, **kw)
        if self.n <= 1:
            return [o.outputs[0].text for o in outs]
        return [[c.text for c in o.outputs] for o in outs]
