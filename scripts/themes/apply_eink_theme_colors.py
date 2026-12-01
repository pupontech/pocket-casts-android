#!/usr/bin/env python3
"""Idempotently applies Theme.ThemeType.E_INK branches to auto-generated ThemeColor.kt.

Usage after rebasing onto upstream Automattic/pocket-casts-android when ThemeColor.kt conflicts:
    git checkout --theirs modules/services/ui/src/main/java/au/com/shiftyjelly/pocketcasts/ui/theme/ThemeColor.kt
    python scripts/themes/apply_eink_theme_colors.py
"""

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]
THEME_COLOR_KT = (
    REPO_ROOT
    / "modules/services/ui/src/main/java/au/com/shiftyjelly/pocketcasts/ui/theme/ThemeColor.kt"
)

WHITE = "0xFFFFFFFF.toInt()"
BLACK = "0xFF000000.toInt()"
CHARCOAL = "0xFF222222.toInt()"
DARK_GRAY = "0xFF333333.toInt()"
MID_DARK = "0xFF555555.toInt()"
LIGHT_GRAY = "0xFFE6E6E6.toInt()"
TRACK_GRAY = "0xFFCCCCCC.toInt()"
DISABLED = "0xFF888888.toInt()"
VEIL = "0x80000000.toInt()"
TRANSPARENT_WHITE = "0x00FFFFFF.toInt()"


def eink_color(fn_name: str) -> str:
    if fn_name in (
        "primaryUi01",
        "primaryUi02",
        "primaryUi03",
        "primaryUi04",
        "primaryUi06",
        "secondaryUi01",
        "primaryField01",
        "primaryField02",
        "primaryField02Active",
        "secondaryField01",
        "primaryInteractive02",
        "podcastInteractive02",
        "podcastInteractive04",
        "support07",
        "contrast01",
        "contrast02",
        "playerBackground01",
        "playerBackground02",
    ):
        return WHITE
    if fn_name.startswith("podcastUi"):
        return WHITE
    if fn_name in (
        "primaryUi01Active",
        "primaryUi02Selected",
        "primaryUi02Active",
        "primaryField01Active",
        "secondaryField01Active",
        "primaryInteractive02Hover",
        "primaryInteractive02Active",
        "playerContrast06",
        "contrast03",
    ):
        return LIGHT_GRAY
    if fn_name in ("playerContrast05", "contrast04"):
        return TRACK_GRAY
    if fn_name in (
        "primaryText02",
        "secondaryText02",
        "primaryIcon02",
        "primaryIcon03",
        "playerContrast02",
        "podcastText02",
    ):
        return CHARCOAL
    if fn_name == "playerContrast03":
        return DARK_GRAY
    if fn_name == "playerContrast04":
        return MID_DARK
    if fn_name == "primaryInteractive01Disabled":
        return DISABLED
    if fn_name == "veil":
        return VEIL
    if fn_name.startswith("imageFilter"):
        return TRANSPARENT_WHITE
    return BLACK


def main() -> None:
    text = THEME_COLOR_KT.read_text(encoding="utf-8")
    # Strip any prior E_INK branches so the script is 100% idempotent.
    text = re.sub(
        r"\r?\n\s*Theme\.ThemeType\.E_INK ->\r?\n\s*[^\r\n]+\r?\n",
        "\n",
        text,
    )

    lines = text.splitlines(keepends=True)
    out: list[str] = []
    current_fn: str | None = None
    count = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        match = re.search(r"@ColorInt fun (\w+)\(", line)
        if match:
            current_fn = match.group(1)
        out.append(line)
        if "Theme.ThemeType.DARK_CONTRAST ->" in line and current_fn:
            i += 1
            out.append(lines[i])
            out.append("\n            Theme.ThemeType.E_INK ->\n")
            out.append(f"                {eink_color(current_fn)}\n")
            count += 1
        i += 1

    THEME_COLOR_KT.write_text("".join(out), encoding="utf-8")
    print(f"Applied Theme.ThemeType.E_INK to {count} functions in {THEME_COLOR_KT.name}")


if __name__ == "__main__":
    main()
