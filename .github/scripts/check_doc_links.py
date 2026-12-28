#!/usr/bin/env python3

# LICENSE HEADER MANAGED BY add-license-header
#
# Copyright 2018 Kornia Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Check that links in the org's markdown documents still resolve.

Written after an audit found several dead pointers in Kornia's docs that
nobody had noticed:

  * a Code of Conduct routing reports to edgar.riba@arraiy.com, an address
    at a company that no longer operates
  * a link to bubbaloop.kornia.org, a domain that does not resolve
  * a footer link to news.html, a file that was never committed

Relative links are checked against the filesystem and fail the run.
External links are checked over the network, and only genuine deaths
(404/410, DNS failure) fail; hosts that merely refuse robots are reported
as unverified, because a 403 from bot protection says nothing about
whether the page exists.

Links to numbered issues and pull requests of kornia/kornia are counted
but not probed. The release notes in CHANGELOG.md link over 1,200 pull
requests, and probing them one at a time took the weekly job past its time
limit. Those pages stay up once created (nobody can delete a pull request,
and only an admin can delete an issue), and a wrong number usually opens
another issue or pull request, which a probe would not catch either.

Email addresses are reported for human review: whether a mailbox is
monitored cannot be determined from here, and that is exactly how the
arraiy address survived for years.
"""

from __future__ import annotations

import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
TIMEOUT = 25
UA = "Mozilla/5.0 (compatible; kornia-link-check/1.0; +https://www.kornia.org/)"

INCONCLUSIVE = {202, 401, 403, 405, 429, 503, 999}
SKIP_DIRS = {".git", "node_modules", ".venv", "target", "__pycache__"}

# A numbered issue or pull request page of this repository; see the module docstring.
OWN_NUMBERED_PAGE_RE = re.compile(r"https?://github\.com/kornia/kornia/(?:issues|pull)/\d+/?(?:[#?].*)?")

# Colab links return HTTP 200 for their app shell even when the backing GitHub
# notebook returns 404. Rewrite them to the underlying GitHub blob URL when
# probing so missing notebooks fail loudly.
COLAB_GITHUB_RE = re.compile(
    r"https?://colab\.(?:research|sandbox)\.google\.com/github/([^/\s]+/[^/\s]+/blob/[^/\s]+/[^\s)>\"'`]+)"
)

# [text](url) and bare <url>
LINK_RE = re.compile(r"\[[^\]]*\]\(\s*<?([^)\s>]+)>?\s*(?:\"[^\"]*\")?\s*\)")
AUTOLINK_RE = re.compile(r"<((?:https?://|mailto:)[^>\s]+)>")

errors: list[str] = []
notes: list[str] = []

# Things that look like an address but are not a mailbox.
NOT_MAILBOXES = re.compile(r"@(?:\d+x)?\.(?:png|jpe?g|svg|gif|webp|ico)$|^git@", re.I)

COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
BACKTICK_FENCE_RE = re.compile(r"^```.*?^```", re.S | re.M)
TILDE_FENCE_RE = re.compile(r"^~~~.*?^~~~", re.S | re.M)
INDENTED_CODE_RE = re.compile(r"(?:^|\n[ \t]*\n)(?:(?: {4}|\t)(?![-*+] |\d+\. )[^\n]*(?:\n|$))+")
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")


def strip_noncontent(text: str) -> str:
    """Drop HTML comments and code so template snippets are not treated as links.

    kornia/kornia's BACKERS.md documents how to add a sponsor logo with an
    example `![Name](./logos/name.svg)` inside an HTML comment. That file
    does not exist and is not meant to; flagging it would be a false alarm.
    """
    text = COMMENT_RE.sub("", text)
    text = BACKTICK_FENCE_RE.sub("", text)
    text = TILDE_FENCE_RE.sub("", text)
    text = INDENTED_CODE_RE.sub("\n", text)
    return INLINE_CODE_RE.sub("", text)


def markdown_files() -> list[Path]:
    """Collect the markdown-formatted files whose links should be checked."""
    out: list[Path] = []
    for p in ROOT.rglob("*.md"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        out.append(p)
    # llms.txt / llms-full.txt are markdown-formatted; keep their links honest too
    out.extend(ROOT.glob("docs/source/_extra/llms*.txt"))
    return sorted(out)


def colab_files() -> list[Path]:
    """Collect Sphinx RST and Python source files that may contain Colab notebook links."""
    out: list[Path] = []
    for base, pattern in (("docs/source", "*.rst"), ("kornia", "*.py")):
        root_dir = ROOT / base
        if not root_dir.exists():
            continue
        for p in root_dir.rglob(pattern):
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            out.append(p)
    return sorted(out)


def probe_target(url: str) -> str:
    """Return the URL to probe; rewrite Colab GitHub links to the underlying GitHub file."""
    m = COLAB_GITHUB_RE.fullmatch(url)
    if m:
        return f"https://github.com/{m.group(1)}"
    return url


def is_stale_tutorials_source(url: str) -> bool:
    """Return True if url (or its Colab backing target) points to kornia/tutorials/blob/master/source/."""
    parsed = urlparse(probe_target(url))
    return parsed.netloc.lower() in {"github.com", "www.github.com"} and parsed.path.startswith(
        "/kornia/tutorials/blob/master/source/"
    )


def collect_colab_links(external: dict[str, list[str]]) -> None:
    """Collect Colab notebook links from Sphinx RST and Python docstrings and flag stale source/ paths."""
    for path in colab_files():
        rel = path.relative_to(ROOT)
        text = path.read_text(encoding="utf-8", errors="ignore")
        for match in COLAB_GITHUB_RE.finditer(text):
            url = match.group(0).rstrip(".,;:")
            external.setdefault(url, []).append(str(rel))

    for url, locs in sorted(external.items()):
        if is_stale_tutorials_source(url):
            where = ", ".join(sorted(set(locs)))
            errors.append(f"{where}: stale kornia/tutorials 'source/' path (moved to 'nbs/'): {url}")


def probe(url: str) -> tuple[str, object]:
    """Fetch a URL and classify it as ok, dead, or unverified."""
    # Only http/https reach this point: callers filter on the parsed scheme.
    req = urllib.request.Request(probe_target(url), headers={"User-Agent": UA}, method="GET")  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:  # noqa: S310
            return "ok", resp.status
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 410):
            return "dead", exc.code
        return "unverified", exc.code
    except urllib.error.URLError as exc:
        reason = str(exc.reason)
        if "Name or service not known" in reason or "nodename nor servname" in reason:
            return "dead", "DNS"
        return "unverified", reason[:60]
    except Exception as exc:  # noqa: BLE001
        return "unverified", type(exc).__name__


def main() -> int:  # noqa: C901
    """Scan the docs for dead links; return a non-zero exit code if any are found."""
    # --offline skips every network probe, so pull requests get a fast,
    # deterministic check. The networked run is scheduled, where a
    # third-party blip costs a red cron job rather than a blocked PR.
    errors.clear()
    notes.clear()
    offline = "--offline" in sys.argv

    files = markdown_files()
    if not files:
        print("no markdown files found")
        return 0

    external: dict[str, list[str]] = {}
    own_pages: dict[str, list[str]] = {}
    emails: dict[str, list[str]] = {}

    for path in files:
        rel = path.relative_to(ROOT)
        text = strip_noncontent(path.read_text(encoding="utf-8"))

        targets = (
            set(LINK_RE.findall(text))
            | set(AUTOLINK_RE.findall(text))
            | {m.group(0).rstrip(".,;:") for m in COLAB_GITHUB_RE.finditer(text)}
        )

        for target in targets:
            target = target.strip()
            if not target:
                continue

            if target.startswith("mailto:"):
                emails.setdefault(target[7:], []).append(str(rel))
                continue

            parsed = urlparse(target)
            if parsed.scheme in {"http", "https"}:
                links = own_pages if OWN_NUMBERED_PAGE_RE.fullmatch(target) else external
                links.setdefault(target, []).append(str(rel))
                continue
            if parsed.scheme:
                continue  # tel:, data:, etc.
            if target.startswith("#"):
                continue  # in-document anchor; heading slugs are not worth guessing

            local = (path.parent / parsed.path).resolve()
            if not local.exists():
                errors.append(f"{rel}: relative link '{target}' does not exist on disk")

    collect_colab_links(external)

    # Bare email addresses outside markdown link syntax, e.g. in prose.
    for path in files:
        rel = path.relative_to(ROOT)
        # The trailing group must not be [\w.-]+, or a sentence-ending period
        # gets swallowed into the address ("hello@kornia.org." != the mailbox).
        addr_re = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
        body = strip_noncontent(path.read_text(encoding="utf-8"))
        for addr in set(re.findall(addr_re, body)):
            if NOT_MAILBOXES.search(addr):
                continue  # image filename or an SSH remote, not an address
            emails.setdefault(addr, []).append(str(rel))

    mode = "offline" if offline else "networked"
    print(
        f"{len(files)} markdown file(s), {len(external)} external link(s), "
        f"{len(own_pages)} kornia/kornia issue and pull request link(s) (not probed), "
        f"{len(emails)} email address(es)  [{mode}]\n"
    )

    for url in () if offline else sorted(external):
        verdict, status = probe(url)
        where = ", ".join(sorted(set(external[url])))
        if verdict == "dead":
            errors.append(f"{where}: DEAD ({status}) {url}")
            print(f"DEAD        {status}  {url}")
        elif verdict == "unverified":
            notes.append(f"{where}: unverified ({status}) {url}")
            print(f"unverified  {status}  {url}")

    if emails:
        print("\nEmail addresses referenced (verify a human still reads these):")
        for addr in sorted(emails):
            domain = addr.split("@")[-1]
            verdict, status = ("skipped", "-") if offline else probe(f"https://{domain}")
            flag = "  <-- domain does not resolve" if (verdict, status) == ("dead", "DNS") else ""
            if flag:
                errors.append(
                    f"{', '.join(sorted(set(emails[addr])))}: email domain {domain} does not resolve ({addr})"
                )
            print(f"  {addr:<40} {', '.join(sorted(set(emails[addr])))}{flag}")

    if notes:
        print(f"\n{len(notes)} unverified (host refused an automated request; not proof of breakage)")

    if errors:
        print("\nErrors:")
        for e in errors:
            print(f"  {e}")
        return 1

    print("\nno dead links")
    return 0


if __name__ == "__main__":
    sys.exit(main())
