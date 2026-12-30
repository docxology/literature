"""Exercise link reporting in a standalone copy, without external services."""
from pathlib import Path
import shutil
import subprocess
import sys


def test_count_only_scanned_pages_and_report_real_missing_links(tmp_path: Path) -> None:
    root = tmp_path / "standalone"
    script = root / "scripts" / "check_docs_links.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / script.name, script)
    for folder in ("docs/manuscript", "manuscript", "output"):
        excluded = root / folder / "chapter.md"
        excluded.parent.mkdir(parents=True)
        excluded.write_text("[Excluded](missing.md)", encoding="utf-8")
    page = root / "README.md"
    page.write_text("[Guide](docs/guide.markdown)", encoding="utf-8")
    guide = root / "docs" / "guide.markdown"
    guide.write_text("[Home](../README.md)", encoding="utf-8")

    def check() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", str(script)], cwd=root, text=True, capture_output=True, timeout=30
        )

    result = check()
    assert result.returncode == 0, result.stderr
    assert "in 2 public Markdown files" in result.stdout
    # README.md exists at the repository root, but this link means docs/README.md.
    guide.write_text("[Wrong directory](README.md)", encoding="utf-8")
    result = check()
    assert result.returncode == 1
    assert "docs/guide.markdown:1 -> README.md" in result.stderr

    guide.write_text("[Missing](nowhere.md)", encoding="utf-8")
    result = check()
    assert result.returncode == 1
    assert "1 broken relative link(s)" in result.stderr
    assert "docs/guide.markdown:1 -> nowhere.md" in result.stderr
