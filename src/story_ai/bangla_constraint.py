"""Strict Bangla-script token-level decoder constraint (UTF-8 7-state DFA).

Enforces 100% pure Bengali Unicode output during HuggingFace `model.generate()`
so small multilingual models (such as Qwen2.5-0.5B/1.5B) can NEVER drift into
Chinese, English, Hindi, Arabic, Cyrillic, or broken UTF-8 bytes — even when
prompted in Banglish.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any
import unicodedata


# Allowed ASCII bytes at character boundary (state 0):
# whitespace (\t, \n, \r, space) + markdown/punctuation (! " # ' ( ) * , - . : ; ?)
# Deliberately excludes A-Z, a-z, and 0-9 (model uses Bengali digits ০-৯).
ALLOWED_ASCII_BYTES: frozenset[int] = frozenset(
    {9, 10, 13, 32, 33, 34, 35, 39, 40, 41, 42, 44, 45, 46, 58, 59, 63}
)

# Assigned Bengali Unicode characters: U+0980..U+09BF (E0 A6 xx) and U+09C0..U+09FF (E0 A7 xx)
VALID_A6_BYTES: frozenset[int] = frozenset(
    b for b in range(0x80, 0xC0) if unicodedata.category(chr(0x0980 + (b - 0x80))) != "Cn"
)
VALID_A7_BYTES: frozenset[int] = frozenset(
    b for b in range(0x80, 0xC0) if unicodedata.category(chr(0x09C0 + (b - 0x80))) != "Cn"
)

# Typographic punctuation & Bangla conjunct controls under E2 80 xx:
# ZWNJ (8C), ZWJ (8D), en-dash (93), em-dash (94), curly quotes (98, 99, 9C, 9D), ellipsis (A6)
VALID_E2_80_BYTES: frozenset[int] = frozenset({0x8C, 0x8D, 0x93, 0x94, 0x98, 0x99, 0x9C, 0x9D, 0xA6})

NUM_STATES = 7
_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

# Non-Bangla script stripper for external backends (GGUF / Ollama) where LogitsProcessor is unavailable
_NON_BANGLA_SCRIPT_RE = re.compile(
    r"[A-Za-z\u00C0-\u024F\u0400-\u04FF\u0600-\u06FF\u0900-\u0963\u0966-\u097F"
    r"\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uFF00-\uFFEF]+"
)


def _gpt2_unicode_to_byte() -> dict[str, int]:
    """Build inverse GPT-2 byte-level BPE mapping (used by Qwen2, Llama 3, GPT-2, RoBERTa)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B = _gpt2_unicode_to_byte()


def step_bangla_utf8_byte(state: int, byte_val: int) -> int:
    """Advance the 7-state strict Bangla UTF-8 DFA by one byte. Returns -1 if disallowed."""
    if state == 0:
        if byte_val in ALLOWED_ASCII_BYTES:
            return 0
        if byte_val == 0xE0:
            return 1
        if byte_val == 0xE2:
            return 4
        return -1
    if state == 1:
        if byte_val == 0xA6:
            return 2
        if byte_val == 0xA7:
            return 3
        if byte_val == 0xA5:
            return 5
        return -1
    if state == 2:
        return 0 if byte_val in VALID_A6_BYTES else -1
    if state == 3:
        return 0 if byte_val in VALID_A7_BYTES else -1
    if state == 4:
        return 6 if byte_val == 0x80 else -1
    if state == 5:
        return 0 if byte_val in (0xA4, 0xA5) else -1
    if state == 6:
        return 0 if byte_val in VALID_E2_80_BYTES else -1
    return -1


def is_valid_strict_bangla_bytes(raw: bytes, start_state: int = 0) -> int:
    """Run raw UTF-8 bytes through the strict Bangla DFA. Returns end state or -1."""
    cur = start_state
    for b in raw:
        cur = step_bangla_utf8_byte(cur, b)
        if cur == -1:
            return -1
    return cur


@dataclass
class BanglaDFATable:
    """Precomputed token allowance and transition table for strict Bangla generation."""

    vocab_size: int
    allowed: list[list[bool]]
    next_state: list[list[int]]
    _mask_cache: dict[tuple[str, int], list[Any]]


def _extract_token_bytes(tokenizer: Any, vocab: dict[str, int], is_byte_level_bpe: bool) -> dict[int, bytes]:
    """Recover exact raw UTF-8 bytes for every non-special token in a tokenizer vocab."""
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    result: dict[int, bytes] = {}

    for piece, tid in vocab.items():
        if tid in special_ids or tid < 0:
            continue
        if is_byte_level_bpe:
            try:
                result[tid] = bytes(_GPT2_U2B[ch] for ch in piece)
                continue
            except KeyError:
                pass

        byte_match = _BYTE_TOKEN_RE.match(piece)
        if byte_match:
            result[tid] = bytes([int(byte_match.group(1), 16)])
        else:
            # SentencePiece uses U+2581 ('▁') for leading spaces
            cleaned = piece.replace("\u2581", " ")
            result[tid] = cleaned.encode("utf-8", errors="ignore")

    return result


def build_bangla_dfa_table(tokenizer: Any, vocab_size: int | None = None) -> BanglaDFATable:
    """Compile the 7-state strict Bangla token mask table for a HuggingFace tokenizer."""
    vocab: dict[str, int] = tokenizer.get_vocab()
    inferred_size = max([len(tokenizer)] + ([max(vocab.values()) + 1] if vocab else [0]))
    size = max(int(vocab_size or 0), inferred_size)

    is_byte_level_bpe = False
    if "Ġ" in vocab:
        try:
            is_byte_level_bpe = tokenizer.convert_tokens_to_string(["Ġ"]) == " "
        except Exception:
            is_byte_level_bpe = False

    token_bytes = _extract_token_bytes(tokenizer, vocab, is_byte_level_bpe)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        special_ids.add(eos_id)
    elif isinstance(eos_id, (list, tuple, set)):
        special_ids.update(int(x) for x in eos_id if x is not None)

    allowed = [[False] * size for _ in range(NUM_STATES)]
    next_state = [[-1] * size for _ in range(NUM_STATES)]

    # Allow EOS / special stop tokens only at complete UTF-8 character boundary (state 0)
    for tid in special_ids:
        if 0 <= tid < size:
            allowed[0][tid] = True
            next_state[0][tid] = 0

    for tid, raw in token_bytes.items():
        if tid >= size or not raw:
            continue
        for s in range(NUM_STATES):
            end_s = is_valid_strict_bangla_bytes(raw, start_state=s)
            if end_s != -1:
                allowed[s][tid] = True
                next_state[s][tid] = end_s

    # Prune any transitions leading to dead-end states (states with zero outgoing tokens)
    changed = True
    while changed:
        changed = False
        live_states = {s for s in range(NUM_STATES) if any(allowed[s])}
        for s in range(NUM_STATES):
            for tid in range(size):
                if allowed[s][tid] and next_state[s][tid] not in live_states:
                    allowed[s][tid] = False
                    next_state[s][tid] = -1
                    changed = True

    return BanglaDFATable(
        vocab_size=size,
        allowed=allowed,
        next_state=next_state,
        _mask_cache={},
    )


def create_bangla_logits_processor(table: BanglaDFATable, device: Any) -> Any:
    """Create a HuggingFace LogitsProcessor enforcing strict Bangla Unicode generation."""
    import torch
    from transformers import LogitsProcessor

    def _get_disallowed_masks(score_vocab: int) -> list[torch.Tensor]:
        key = (str(device), score_vocab)
        cached = table._mask_cache.get(key)
        if cached is not None:
            return cached

        masks: list[torch.Tensor] = []
        for s in range(NUM_STATES):
            row = table.allowed[s]
            if len(row) < score_vocab:
                padded = row + [False] * (score_vocab - len(row))
            else:
                padded = row[:score_vocab]
            disallowed = ~torch.tensor(padded, dtype=torch.bool, device=device)
            masks.append(disallowed)
        table._mask_cache[key] = masks
        return masks

    class BanglaOnlyLogitsProcessor(LogitsProcessor):
        """Masks every non-Bangla token at each decoding step via the 7-state UTF-8 DFA."""

        def __init__(self) -> None:
            self._started = False
            self._states: list[int] = []

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            batch_size, score_vocab = scores.shape
            disallowed_masks = _get_disallowed_masks(score_vocab)

            if not self._started:
                self._states = [0] * batch_size
                self._started = True
            else:
                for row_idx in range(batch_size):
                    last_tid = int(input_ids[row_idx, -1].item())
                    cur_s = self._states[row_idx]
                    if 0 <= last_tid < table.vocab_size:
                        ns = table.next_state[cur_s][last_tid]
                        self._states[row_idx] = ns if ns != -1 else 0
                    else:
                        self._states[row_idx] = 0

            for row_idx in range(batch_size):
                s = self._states[row_idx]
                mask = disallowed_masks[s]
                # Safety guard: never mask out the entire vocabulary
                if not bool(mask.all().item()):
                    scores[row_idx, mask] = -float("inf")
            return scores

    return BanglaOnlyLogitsProcessor()


def strip_non_bangla_script(text: str) -> str:
    """Remove stray Latin/CJK/Devanagari/Arabic/Cyrillic runs from external backend chunks."""
    if not text:
        return ""
    return _NON_BANGLA_SCRIPT_RE.sub("", text)
