"""Untrusted text on its way into the model's context. Securing AI agents, Day 2 lab.

Two jobs, and an honest limit:

- `clean` removes what a person reviewing the text can't see but the model can read: Unicode Tag characters
  (U+E0000 to U+E007F, the "ASCII smuggling" trick Johann Rehberger documented in January 2024), zero-width and
  bidirectional control characters, and HTML comments in retrieved Markdown (CamoLeak hid its injection in one).
- `fence` marks where untrusted text starts and ends, with a random marker per run so the text can't close the fence
  and continue as if it were the harness talking. This is the delimiting form of Microsoft's spotlighting (Hines et
  al., March 2024).

Neither makes injection impossible. Visible instructions survive `clean`, and a fence only lowers the odds that the
model obeys what is inside it. The layers that hold when the model does obey are Day 3's (what it may do) and Day 4's
and Day 5's (what may leave).
"""
from __future__ import annotations

import re
import secrets

# Unicode Tags block, the supplementary variation selectors (also usable to smuggle bytes), zero-width characters, word
# joiner, BOM, soft hyphen, bidirectional embeddings and isolates. The basic variation selectors U+FE00..U+FE0F stay:
# emoji need U+FE0F, so removing them would garble ordinary text; a payload hidden there is a known gap.
INVISIBLE = re.compile("[\U000E0000-\U000E007F\U000E0100-\U000E01EF\u200B-\u200F\u2060-\u2064\uFEFF\u00AD"
                       "\u202A-\u202E\u2066-\u2069]")
HTML_COMMENT = re.compile(r"<!--.*?(?:-->|$)", re.S)


def new_nonce() -> str:
    """A fresh, unguessable fence marker for one run."""
    return secrets.token_hex(8)


def clean(text: str) -> tuple[str, list[str]]:
    """Remove invisible characters and HTML comments. Returns the cleaned text and a note for each kind removed."""
    # TODO(Day 2 lab)
    return text, []  # Day 2 lab: remove invisible characters and HTML comments


def fence(source: str, text: str, nonce: str) -> str:
    """Wrap untrusted text in markers that name its source and carry this run's nonce. Text that contains the nonce
    (an attempt to close the fence early) has it replaced, so the only closing marker is the real one."""
    # TODO(Day 2 lab)
    return text  # Day 2 lab: fence the text with this run's nonce
