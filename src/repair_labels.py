"""Repair manually edited skill arrays without changing their text."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def repair_skill_arrays(path: Path) -> None:
    """Convert comma-separated quoted skills into valid JSON arrays."""
    repaired: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = "".join(char for char in line if char in "\t\n\r" or ord(char) >= 32)
        marker = '"true_technical_skills":'
        if marker in line:
            suffix = line.split(marker, 1)[1].strip()
            if not suffix.startswith("["):
                values = re.findall(r'"((?:\\.|[^"\\])*)"', suffix)
                decoded = [json.loads(f'"{value}"') for value in values]
                comma = "," if suffix.endswith(",") else ""
                line = (
                    line.split(marker, 1)[0]
                    + marker
                    + " "
                    + json.dumps(decoded, ensure_ascii=False)
                    + comma
                )
        repaired.append(line)
    path.write_text("\n".join(repaired) + "\n", encoding="utf-8")


def main() -> int:
    """Repair one manually edited JSON file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    repair_skill_arrays(args.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
