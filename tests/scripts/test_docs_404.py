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
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.device_agnostic

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_SOURCE = REPO_ROOT / "docs" / "source"
LAYOUT_HTML = DOCS_SOURCE / "_templates" / "layout.html"
CUSTOM_JS = DOCS_SOURCE / "_static" / "js" / "custom.js"
CONF_PY = DOCS_SOURCE / "conf.py"
NODE_BIN = shutil.which("node")


def _run_node(script: str) -> object:
    assert NODE_BIN is not None
    res = subprocess.run([NODE_BIN, "-e", script], check=True, capture_output=True, text=True)  # noqa: S603
    return json.loads(res.stdout)


def _extract_404_script(html_text: str) -> str:
    match = re.search(
        r"\{%\s*if\s+pagename\s*==\s*'404'\s*%\}\s*<script>(.*?)</script>\s*\{%\s*endif\s*%\}",
        html_text,
        re.DOTALL,
    )
    assert match is not None, "Could not locate 404 recovery <script> in docs/source/_templates/layout.html"
    return match.group(1)


def _extract_doc_root_fn(js_text: str) -> str:
    match = re.search(r"(function docRoot\(\)\s*\{.*?\n  \})", js_text, re.DOTALL)
    assert match is not None, "Could not locate docRoot() helper in docs/source/_static/js/custom.js"
    return match.group(1)


def _extract_gtag_regex(conf_text: str) -> re.Pattern[str]:
    tree = ast.parse(conf_text)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_GTAG_SCRIPTS_RE":
                    assert isinstance(node.value, ast.Call)
                    pattern = ast.literal_eval(node.value.args[0])
                    assert isinstance(pattern, str)
                    return re.compile(pattern, re.IGNORECASE | re.DOTALL)
    raise AssertionError("_GTAG_SCRIPTS_RE assignment not found in docs/source/conf.py")


@pytest.mark.skipif(NODE_BIN is None, reason="node is required to execute docs JS snippets")
@pytest.mark.parametrize(
    ("pathname", "search", "hash_", "expected"),
    [
        # Numeric PR previews preserve their version when applying moved-page redirects.
        ("/en/7257/installation.html", "", "", "/en/7257/get-started/installation.html"),
        ("/en/7257/installation.html", "?q=1", "#pip", "/en/7257/get-started/installation.html?q=1#pip"),
        ("/en/7257/does-not-exist.html", "", "", None),
        # Release tags (including patch and prerelease suffixes) preserve their version.
        ("/en/v0.9.2/installation.html", "", "", "/en/v0.9.2/get-started/installation.html"),
        ("/en/0.5.10/community/governance.html", "", "", "/en/0.5.10/get-started/governance.html"),
        ("/en/v0.10.0rc1/utils.html", "", "", "/en/v0.10.0rc1/image.html"),
        ("/en/v0.9.2/unknown-page.html", "", "", None),
        # Standard stable/latest moved pages preserve their version.
        ("/en/latest/faqs.html", "", "", "/en/latest/community/faqs.html"),
        ("/en/stable/tutorials.html", "", "#top", "https://www.kornia.org/tutorials/#top"),
        # Missing-version /en/<page> URLs recover into /en/stable/.
        ("/en/get-started/governance.html", "", "", "/en/stable/get-started/governance.html"),
        ("/en/genindex.html", "", "", "/en/stable/genindex.html"),
        ("/en/augmentation.html", "", "#kornia.augmentation", "/en/stable/augmentation.html#kornia.augmentation"),
        # Missing-version + moved page resolves in one hop.
        ("/en/installation.html", "", "", "/en/stable/get-started/installation.html"),
        ("/en/tutorials.html", "", "", "https://www.kornia.org/tutorials/"),
        # Avoid redirect loops on 404.html or bare version paths.
        ("/en/404.html", "", "", None),
        ("/en/stable/404.html", "", "", None),
        ("/en/7257", "", "", None),
    ],
)
def test_404_recovery_routing(pathname: str, search: str, hash_: str, expected: str | None) -> None:
    script = _extract_404_script(LAYOUT_HTML.read_text(encoding="utf-8"))
    harness = f"""
let redirected = null;
global.window = {{
  location: {{
    pathname: {json.dumps(pathname)},
    search: {json.dumps(search)},
    hash: {json.dumps(hash_)},
    replace: (url) => {{ redirected = url; }},
  }},
}};
{script}
process.stdout.write(JSON.stringify(redirected));
"""
    assert _run_node(harness) == expected


@pytest.mark.skipif(NODE_BIN is None, reason="node is required to execute docs JS snippets")
@pytest.mark.parametrize(
    ("pagename", "content_root", "index_href", "expected_root"),
    [
        # 404 pages rewrite "./" to the absolute version prefix from <link rel="index">.
        ("404", "./", "/en/7257/genindex.html", "/en/7257/"),
        ("404", "./", "/en/stable/genindex.html", "/en/stable/"),
        ("404", "./", None, "/en/stable/"),
        # Non-404 noindex utility pages (search, genindex, py-modindex) keep their relative root.
        ("search", "./", "genindex.html", "./"),
        ("genindex", "./", "genindex.html", "./"),
        ("py-modindex", "./", "genindex.html", "./"),
        # Normal nested pages keep their Sphinx content_root.
        ("applications/image_matching", "../", "../genindex.html", "../"),
    ],
)
def test_custom_js_doc_root_scoped_to_404(
    pagename: str, content_root: str, index_href: str | None, expected_root: str
) -> None:
    doc_root_fn = _extract_doc_root_fn(CUSTOM_JS.read_text(encoding="utf-8"))
    harness = f"""
global.DOCUMENTATION_OPTIONS = {{ pagename: {json.dumps(pagename)} }};
global.document = {{
  documentElement: {{
    getAttribute: (name) => (name === "data-content_root" ? {json.dumps(content_root)} : null),
  }},
  querySelector: (sel) => {{
    if (sel === 'link[rel="index"]' && {json.dumps(index_href)} !== null) {{
      return {{ getAttribute: (name) => (name === "href" ? {json.dumps(index_href)} : null) }};
    }}
    return null;
  }},
}};
{doc_root_fn}
process.stdout.write(JSON.stringify(docRoot()));
"""
    assert _run_node(harness) == expected_root


def test_conf_gtag_regex_strips_404_analytics() -> None:
    gtag_re = _extract_gtag_regex(CONF_PY.read_text(encoding="utf-8"))
    sample = (
        '<meta name="robots" content="noindex, follow" />\n'
        '        <script async src="https://www.googletagmanager.com/gtag/js?id=G-YSCFZB2WDV"></script>\n'
        "        <script>\n"
        "            window.dataLayer = window.dataLayer || [];\n"
        "            function gtag(){dataLayer.push(arguments);}\n"
        "            gtag('js', new Date());\n"
        "            gtag('config', 'G-YSCFZB2WDV');\n"
        "        </script>\n"
        '<script type="application/json" id="kornia-navbar-menus">{}</script>'
    )
    cleaned = gtag_re.sub("", sample)
    assert "googletagmanager.com/gtag/js" not in cleaned
    assert "gtag('config'" not in cleaned
    assert 'id="kornia-navbar-menus"' in cleaned
    assert 'content="noindex, follow"' in cleaned


def test_rendered_docs_404_and_search_html() -> None:
    html_dir_env = os.environ.get("KORNIA_DOCS_HTML_DIR")
    html_dir = Path(html_dir_env) if html_dir_env else REPO_ROOT / "docs" / "build" / "html"
    if not html_dir.exists():
        if html_dir_env:
            pytest.fail(f"KORNIA_DOCS_HTML_DIR does not exist: {html_dir}")
        pytest.skip("docs/build/html not built locally")

    not_found = (html_dir / "404.html").read_text(encoding="utf-8")
    assert "googletagmanager.com/gtag/js" not in not_found
    assert "gtag('config'" not in not_found
    assert 'rel="canonical"' not in not_found
    assert "DOCUMENTATION_OPTIONS.pagename = '404'" in not_found
    assert "resolveMoved" in not_found

    search_html = (html_dir / "search.html").read_text(encoding="utf-8")
    assert "DOCUMENTATION_OPTIONS.pagename = 'search'" in search_html
    assert "googletagmanager.com/gtag/js" in search_html
    assert "resolveMoved" not in search_html
