#!/usr/bin/env python3
"""Initialize ORBIT theta from questionnaire and save to Hermes state dir."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orbit.preferences import load_questionnaire, theta_from_questionnaire

QUESTIONNAIRE = ROOT / "data" / "questionnaire.json"
STATE_DIR = Path.home() / ".hermes" / "orbit-state"
THETA_PATH = STATE_DIR / "theta.json"
PREFS_COPY = STATE_DIR / "preferences.json"


def main() -> int:
    q = load_questionnaire(QUESTIONNAIRE)
    model = theta_from_questionnaire(q)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    model.save(THETA_PATH)
    PREFS_COPY.write_text(json.dumps(q, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Profile: {q.get('profile_name', 'default')}")
    print(f"Saved theta -> {THETA_PATH}")
    print(f"Saved preferences copy -> {PREFS_COPY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
