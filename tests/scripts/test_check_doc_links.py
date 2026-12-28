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
import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parent.parent.parent / ".github" / "scripts" / "check_doc_links.py"
_SPEC = importlib.util.spec_from_file_location("check_doc_links", _SCRIPT)
assert _SPEC is not None
assert _SPEC.loader is not None
check_doc_links = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = check_doc_links
_SPEC.loader.exec_module(check_doc_links)

pytestmark = pytest.mark.device_agnostic


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://colab.research.google.com/github/kornia/tutorials/blob/master/nbs/image_stitching.ipynb",
            "https://github.com/kornia/tutorials/blob/master/nbs/image_stitching.ipynb",
        ),
        (
            "https://colab.sandbox.google.com/github/kornia/tutorials/blob/master/nbs/hello_world_tutorial.ipynb",
            "https://github.com/kornia/tutorials/blob/master/nbs/hello_world_tutorial.ipynb",
        ),
        (
            "https://www.kornia.org/tutorials/",
            "https://www.kornia.org/tutorials/",
        ),
    ],
)
def test_probe_target_rewrites_colab_github_urls(url: str, expected: str) -> None:
    assert check_doc_links.probe_target(url) == expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/kornia/tutorials/blob/master/source/image_stitching.ipynb", True),
        ("https://colab.research.google.com/github/kornia/tutorials/blob/master/source/image_stitching.ipynb", True),
        ("https://colab.sandbox.google.com/github/kornia/tutorials/blob/master/source/zca_whitening.ipynb", True),
        ("https://github.com/kornia/tutorials/blob/master/nbs/image_stitching.ipynb", False),
        ("https://colab.research.google.com/github/mykornia/tutorials/blob/master/source/hello_world.ipynb", False),
        ("https://example.com/search?q=kornia/tutorials/blob/master/source/foo.ipynb", False),
        ("https://github.com/other/repo/blob/main/README.md#kornia/tutorials/blob/master/source/foo.ipynb", False),
    ],
)
def test_is_stale_tutorials_source_exact_repo_and_path(url: str, expected: bool) -> None:
    assert check_doc_links.is_stale_tutorials_source(url) is expected


def test_markdown_html_anchor_colab_extracted_and_comments_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_url = "https://colab.sandbox.google.com/github/kornia/tutorials/blob/master/nbs/hello_world_tutorial.ipynb"
    commented_stale = "https://colab.sandbox.google.com/github/kornia/tutorials/blob/master/source/commented_out.ipynb"
    (tmp_path / "README.md").write_text(
        f'<a href="{live_url}">Try it Now</a>\n<!-- <a href="{commented_stale}">Old</a> -->\n',
        encoding="utf-8",
    )

    probed: list[str] = []

    def fake_probe(url: str) -> tuple[str, int]:
        probed.append(url)
        return ("ok", 200)

    monkeypatch.setattr(check_doc_links, "ROOT", tmp_path)
    monkeypatch.setattr(check_doc_links, "probe", fake_probe)
    monkeypatch.setattr(sys, "argv", ["check_doc_links.py"])

    assert check_doc_links.main() == 0
    assert probed == [live_url]


def test_markdown_html_anchor_stale_source_fails_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stale_url = "https://colab.sandbox.google.com/github/kornia/tutorials/blob/master/source/hello_world_tutorial.ipynb"
    (tmp_path / "README.md").write_text(f'<a href="{stale_url}">Try it Now</a>\n', encoding="utf-8")

    monkeypatch.setattr(check_doc_links, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["check_doc_links.py", "--offline"])

    assert check_doc_links.main() == 1
    assert any("stale kornia/tutorials 'source/' path" in e for e in check_doc_links.errors)


def test_unrelated_repo_and_query_string_pass_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "README.md").write_text(
        "[query](https://example.com/?q=kornia/tutorials/blob/master/source/foo.ipynb)\n",
        encoding="utf-8",
    )
    rst_dir = tmp_path / "docs" / "source"
    rst_dir.mkdir(parents=True)
    (rst_dir / "example.rst").write_text(
        "https://colab.research.google.com/github/mykornia/tutorials/blob/master/source/hello_world.ipynb\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(check_doc_links, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["check_doc_links.py", "--offline"])

    assert check_doc_links.main() == 0


def test_markdown_tilde_and_indented_code_blocks_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stale_url = "https://colab.research.google.com/github/kornia/tutorials/blob/master/source/example.ipynb"
    (tmp_path / "README.md").write_text(
        f"~~~text\n{stale_url}\n~~~\n\nIndented example:\n\n    {stale_url}\n",
        encoding="utf-8",
    )

    probed: list[str] = []
    monkeypatch.setattr(check_doc_links, "ROOT", tmp_path)
    monkeypatch.setattr(check_doc_links, "probe", lambda u: (probed.append(u) or ("ok", 200)))
    monkeypatch.setattr(sys, "argv", ["check_doc_links.py"])

    assert check_doc_links.main() == 0
    assert probed == []
