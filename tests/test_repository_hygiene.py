"""Check relative documentation links and obvious accidental private-path leaks."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RepositoryHygieneTests(unittest.TestCase):
    def test_documentation_links(self):
        for document in ROOT.rglob("*.md"):
            if any(part.startswith(".git") or part in ("outputs", "__pycache__") for part in document.relative_to(ROOT).parts):
                continue
            for link in re.findall(r"\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
                if link.startswith(("https://", "http://", "#", "mailto:")):
                    continue
                target = link.split("#", 1)[0]
                self.assertTrue((document.parent / target).exists(), f"Broken link: {document.name}: {target}")

    def test_no_local_absolute_paths_in_outputs(self):
        for folder in (ROOT / "results", ROOT / "docs", ROOT / "data"):
            for file in folder.rglob("*"):
                if file.suffix in (".json", ".md", ".csv"):
                    contents = file.read_text(encoding="utf-8")
                    self.assertIsNone(re.search(r"[A-Za-z]:[\\/](?:Users|UserData|Codex)", contents), str(file))


if __name__ == "__main__":
    unittest.main()
