"""JSONC Teacher Personality loader, prompt variable renderer, and grading configuration."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PERSONALITIES_DIR = Path(__file__).resolve().parent / "personalities"


@dataclass
class PersonalityLLMConfig:
    max_tokens: int = 120
    temperature: float = 0.35
    top_p: float = 0.90
    repeat_penalty: float = 1.12
    n_ctx: int = 4096
    stop: list[str] = field(default_factory=list)


@dataclass
class MoveGradingConfig:
    brilliant_min_margin_vs_2nd: float = 12.0
    brilliant_min_win_pct: float = 45.0
    best_max_drop: float = 1.5
    very_good_max_drop: float = 4.0
    good_max_drop: float = 7.5
    mistake_max_drop: float = 15.0
    game_losing_drop: float = 18.0


@dataclass
class TeacherPersonality:
    name: str
    ui_title: str
    welcome_message: str
    system_prompt: str
    user_prompt: str
    llm: PersonalityLLMConfig = field(default_factory=PersonalityLLMConfig)
    grading: MoveGradingConfig = field(default_factory=MoveGradingConfig)
    source_path: Path | None = None
    human_system_prompt: str = ""
    human_user_prompt: str = ""
    bot_system_prompt: str = ""
    bot_user_prompt: str = ""

    def prompts_for(self, mover_kind: str) -> tuple[str, str]:
        """Return `(system_prompt, user_prompt)` tailored for `'human'` or `'bot'` moves."""
        if mover_kind == "bot":
            return (
                self.bot_system_prompt or self.system_prompt,
                self.bot_user_prompt or self.user_prompt,
            )
        return (
            self.human_system_prompt or self.system_prompt,
            self.human_user_prompt or self.user_prompt,
        )


def strip_jsonc_comments(raw: str) -> str:
    """Strip `//` line comments, `/* */` block comments, and trailing commas outside string literals."""
    out: list[str] = []
    n = len(raw)
    i = 0
    in_str = False
    escape = False
    in_line = False
    in_block = False

    while i < n:
        ch = raw[i]
        nxt = raw[i + 1] if i + 1 < n else ""

        if in_line:
            if ch == "\n":
                in_line = False
                out.append(ch)
            i += 1
            continue

        if in_block:
            if ch == "*" and nxt == "/":
                in_block = False
                i += 2
            else:
                if ch == "\n":
                    out.append(ch)
                i += 1
            continue

        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue

        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "/":
            in_line = True
            i += 2
        elif ch == "/" and nxt == "*":
            in_block = True
            i += 2
        else:
            out.append(ch)
            i += 1

    # Remove trailing commas before } or ] outside strings
    no_comments = "".join(out)
    final: list[str] = []
    m = len(no_comments)
    j = 0
    in_str = False
    escape = False
    while j < m:
        ch = no_comments[j]
        if in_str:
            final.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            j += 1
            continue

        if ch == '"':
            in_str = True
            final.append(ch)
            j += 1
        elif ch == ",":
            k = j + 1
            while k < m and no_comments[k] in " \t\r\n":
                k += 1
            if k < m and no_comments[k] in ("}", "]"):
                j += 1
            else:
                final.append(ch)
                j += 1
        else:
            final.append(ch)
            j += 1

    return "".join(final)


def list_personalities() -> list[str]:
    """Return sorted available `.jsonc`/`.json` personality filenames."""
    if not PERSONALITIES_DIR.is_dir():
        return []
    return sorted(
        p.name
        for p in PERSONALITIES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (".jsonc", ".json")
    )


def resolve_personality_path(spec: str | Path | None = None) -> Path:
    """Locate a personality `.jsonc` or `.json` file by path or name."""
    if spec is None or not str(spec).strip():
        default_p = PERSONALITIES_DIR / "teacher.jsonc"
        if default_p.is_file():
            return default_p
        raise FileNotFoundError(f"Default personality file not found at {default_p}")

    raw_str = str(spec).strip()
    p = Path(raw_str)
    candidates = [
        p,
        Path.cwd() / p,
        PERSONALITIES_DIR / raw_str,
        PERSONALITIES_DIR / f"{raw_str}.jsonc",
        PERSONALITIES_DIR / f"{raw_str}.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    avail = list_personalities()
    avail_str = ", ".join(avail) if avail else "(none found)"
    raise FileNotFoundError(
        f"Personality '{raw_str}' not found in {PERSONALITIES_DIR}. Available: {avail_str}"
    )


def _join_prompt_field(val: Any) -> str:
    if isinstance(val, list):
        return "\n".join(str(x) for x in val)
    return str(val or "")


def load_personality(spec: str | Path | None = None) -> TeacherPersonality:
    """Parse a `.jsonc`/`.json` Teacher personality file into a `TeacherPersonality`."""
    path = resolve_personality_path(spec)
    raw_text = path.read_text(encoding="utf-8")
    data = json.loads(strip_jsonc_comments(raw_text))
    if not isinstance(data, dict):
        raise ValueError(f"Personality file {path} must define a JSON object at top level.")

    llm_raw = data.get("llm") or {}
    llm_cfg = PersonalityLLMConfig(
        max_tokens=int(llm_raw.get("max_tokens", 120)),
        temperature=float(llm_raw.get("temperature", 0.35)),
        top_p=float(llm_raw.get("top_p", 0.90)),
        repeat_penalty=float(llm_raw.get("repeat_penalty", 1.12)),
        n_ctx=int(llm_raw.get("n_ctx", 4096)),
        stop=[str(s) for s in (llm_raw.get("stop") or [])],
    )

    grad_raw = data.get("grading") or {}
    grad_cfg = MoveGradingConfig(
        brilliant_min_margin_vs_2nd=float(grad_raw.get("brilliant_min_margin_vs_2nd", 12.0)),
        brilliant_min_win_pct=float(grad_raw.get("brilliant_min_win_pct", 45.0)),
        best_max_drop=float(grad_raw.get("best_max_drop", 1.5)),
        very_good_max_drop=float(grad_raw.get("very_good_max_drop", 4.0)),
        good_max_drop=float(grad_raw.get("good_max_drop", 7.5)),
        mistake_max_drop=float(grad_raw.get("mistake_max_drop", 15.0)),
        game_losing_drop=float(grad_raw.get("game_losing_drop", 18.0)),
    )

    return TeacherPersonality(
        name=str(data.get("name") or path.stem),
        ui_title=str(data.get("ui_title") or "Teacher Says:"),
        welcome_message=str(
            data.get("welcome_message")
            or "Welcome! Make your move and I will explain the chess ideas, tactics, and positional themes behind each play."
        ),
        system_prompt=_join_prompt_field(data.get("system_prompt")),
        user_prompt=_join_prompt_field(data.get("user_prompt")),
        llm=llm_cfg,
        grading=grad_cfg,
        source_path=path,
        human_system_prompt=_join_prompt_field(data.get("human_system_prompt")),
        human_user_prompt=_join_prompt_field(data.get("human_user_prompt")),
        bot_system_prompt=_join_prompt_field(data.get("bot_system_prompt")),
        bot_user_prompt=_join_prompt_field(data.get("bot_user_prompt")),
    )


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return f"{{{key}}}"


def render_prompt_template(template: str, variables: dict[str, Any]) -> str:
    """Format `{variable}` placeholders safely without failing on unknown keys."""
    return str(template or "").format_map(_SafeFormatDict(variables))
