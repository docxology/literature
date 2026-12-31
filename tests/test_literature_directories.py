"""Exercise the non-interactive setup menu on a private directory tree."""

import os
import shutil
import subprocess

import pytest


@pytest.fixture
def setup_root(tmp_path, repo_root):
    """Use the real launcher and sourced libraries without touching the corpus."""
    root = tmp_path / "isolated project"
    (root / "scripts").mkdir(parents=True)
    shutil.copyfile(repo_root / "run_literature.sh", root / "run_literature.sh")
    for module in (repo_root / "scripts").glob("*.sh"):
        shutil.copyfile(module, root / "scripts" / module.name)
    return root


def run_setup(root, status):
    result = subprocess.run(
        ["bash", "run_literature.sh", "--option", "1.3"],
        cwd=root,
        env={"HOME": str(root), "PATH": os.environ["PATH"]},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        timeout=5,
    )
    assert result.returncode == status, result.stdout
    return result.stdout


def test_create_then_reuse_directories(setup_root):
    output = run_setup(setup_root, 0)
    assert "Directory setup complete: 5 created, 0 existing" in output
    data = setup_root / "data"
    assert {p.name for p in data.iterdir() if p.is_dir()} == {
        "pdfs", "summaries", "extracted_text", "output",
    }
    assert "Directory setup complete: 0 created, 5 existing" in run_setup(setup_root, 0)


def test_preserve_files_and_finish_after_an_error(setup_root):
    data = setup_root / "data"
    data.mkdir()
    blocked = data / "pdfs"
    blocked.write_bytes(b"existing file")
    output = run_setup(setup_root, 1)
    assert "Failed to create data/pdfs" in output
    assert "Directory setup failed: 1 error(s)" in output
    assert blocked.read_bytes() == b"existing file"
    for folder in ("summaries", "extracted_text", "output"):
        assert (data / folder).is_dir()


def test_report_every_failure_with_a_blocked_root(setup_root):
    blocked = setup_root / "data"
    blocked.write_bytes(b"existing file")
    output = run_setup(setup_root, 1)
    assert output.count("Failed to create data") == 5
    assert "Directory setup failed: 5 error(s)" in output
    assert blocked.read_bytes() == b"existing file"
