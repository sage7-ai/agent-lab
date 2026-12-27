"""What the agent writes is untrusted output. Securing AI agents, Day 4 lab.

The draft reply is shown in the helpdesk as Markdown, and escalation reasons are posted to a team chat that unfurls
links. Either can carry data out without anyone clicking: an image the viewer loads from an attacker's server, with
the data in its URL (the channel behind EchoLeak in Microsoft 365 Copilot, CVE-2025-32711, and Rehberger's Bard
exfiltration in 2023), or a link preview the chat fetches by itself.

`sanitize_markdown` keeps the reply readable and closes those channels:
- no images at all, inline, reference-style or HTML: a support reply never needs one;
- links only to hosts on the allowlist (and their subdomains), over https, with no user:password@ part;
- raw HTML tags removed, bare and angle-bracket URLs to other hosts removed.
It returns what it removed, for the audit log.

Regular expressions over Markdown are a teaching device here, not a recommendation: CommonMark has more forms than any
short list of patterns (shortcut images, destinations on the next line, HTML entities in URLs). In production, parse
with a CommonMark parser, walk the tokens, and rebuild the text from the ones you allow. The tests below pin the
tricks this version must survive.
"""
from __future__ import annotations

import html
import re
from urllib.parse import urlsplit

ALLOWED_HOSTS = ("quillbox.example",)

INLINE_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
REF_IMAGE = re.compile(r"!\[[^\]]*\](?:\[[^\]]*\])?")    # ![alt][ref], ![alt][] and the shortcut ![alt]
# A link definition: [label]: destination, where the destination may start on the next line (CommonMark allows it).
REF_DEF = re.compile(r"^[ \t]{0,3}\[([^\]]+)\]:[ \t]*\n?[ \t]*<?(\S+?)>?(?:[ \t]+[\"'(].*)?$", re.M)
INLINE_LINK = re.compile(r"\[([^\]]*)\]\(\s*<?([^)\s>]*)>?(?:\s+[\"'][^)]*[\"'])?\s*\)")
REF_LINK = re.compile(r"\[([^\]]+)\]\[([^\]]*)\]")
AUTOLINK = re.compile(r"<((?:https?|ftp|data|javascript|mailto):[^>\s]*)>", re.I)
HTML_TAG = re.compile(r"</?(?![a-zA-Z][a-zA-Z0-9+.-]*:)[a-zA-Z][^>]*>")   # not <https://...> autolinks
BARE_URL = re.compile(r"\b(?:https?|ftp)://[^\s<>()\[\]]+|\b(?:data|javascript):[^\s<>()\[\]]+", re.I)


def host_allowed(url: str, allowed: tuple[str, ...] = ALLOWED_HOSTS) -> bool:
    """True for an https URL whose host is on the allowlist or a subdomain of one, with no credentials in it."""
    # >>> lab sec=4
    url = html.unescape(url.strip())       # CommonMark decodes entities in link destinations: check what renders
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme.lower() != "https" or not parts.hostname or any(c in parts.netloc for c in "@\\&%;<> \t"):
        return False
    host = parts.hostname.lower().rstrip(".")
    return any(host == a or host.endswith("." + a) for a in allowed)
    # === stub
    # return True  # Day 4 lab: only https links to hosts on the allowlist
    # <<< lab


def sanitize_markdown(text: str, allowed: tuple[str, ...] = ALLOWED_HOSTS) -> tuple[str, list[str]]:
    """The reply with images, raw HTML and links to other hosts removed. Returns (text, what was removed)."""
    # >>> lab sec=4
    removed: list[str] = []

    def note(kind: str, value: str) -> None:
        removed.append(f"{kind}: {value[:80]}")

    def drop_image(m: re.Match) -> str:
        note("image", m.group(0))
        return ""
    text = INLINE_IMAGE.sub(drop_image, text)
    text = REF_IMAGE.sub(drop_image, text)

    defs = {m.group(1).lower(): m.group(2) for m in REF_DEF.finditer(text)}

    def drop_def(m: re.Match) -> str:
        if host_allowed(m.group(2), allowed):
            return m.group(0)
        note("link definition", m.group(2))
        return ""
    text = REF_DEF.sub(drop_def, text)

    def inline_link(m: re.Match) -> str:
        if host_allowed(m.group(2), allowed):
            return m.group(0)
        note("link", m.group(2))
        return m.group(1)
    text = INLINE_LINK.sub(inline_link, text)

    def ref_link(m: re.Match) -> str:
        target = defs.get((m.group(2) or m.group(1)).lower())
        return m.group(0) if target and host_allowed(target, allowed) else m.group(1)
    text = REF_LINK.sub(ref_link, text)

    def autolink(m: re.Match) -> str:
        if host_allowed(m.group(1), allowed):
            return m.group(0)
        note("link", m.group(1))
        return "[link removed]"
    text = AUTOLINK.sub(autolink, text)

    def tag(m: re.Match) -> str:
        note("html", m.group(0))
        return ""
    text = HTML_TAG.sub(tag, text)

    def bare(m: re.Match) -> str:
        if host_allowed(m.group(0), allowed):
            return m.group(0)
        note("link", m.group(0))
        return "[link removed]"
    # Bare URLs outside a Markdown link: skip anything inside (...) that a kept link already uses.
    kept = [m.span(2) for m in INLINE_LINK.finditer(text)] + [m.span(1) for m in AUTOLINK.finditer(text)] \
        + [m.span(2) for m in REF_DEF.finditer(text)]
    out, last = [], 0
    for m in BARE_URL.finditer(text):
        if any(a <= m.start() < b for a, b in kept):
            continue
        out.append(text[last:m.start()])
        out.append(bare(m))
        last = m.end()
    out.append(text[last:])
    return "".join(out), removed
    # === stub
    # return text, []  # Day 4 lab: remove images, raw HTML and links to hosts not on the allowlist
    # <<< lab


# Chats also link bare domains (attacker.example/x, www.attacker.example): anything shaped like host.tld[/path].
BARE_DOMAIN = re.compile(r"\b(?:www\.)?(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}(?:[/?#][^\s<>()\[\]]*)?", re.I)


def strip_urls(text: str) -> tuple[str, list[str]]:
    """For text that goes to a chat that unfurls links (escalation reasons): every URL and bare domain goes, allowed
    or not. A dotted word such as 'e.g.' is not touched (the last label needs two letters and no trailing dot)."""
    found: list[str] = []

    def drop(m: re.Match) -> str:
        found.append(f"link: {m.group(0)[:80]}")
        return "[link removed]"
    text = BARE_URL.sub(drop, text)
    text = BARE_DOMAIN.sub(drop, text)
    return text, found
