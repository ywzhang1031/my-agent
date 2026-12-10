from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, TextIO

from prompt_toolkit import PromptSession
from prompt_toolkit.application.current import get_app
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import AnyFormattedText
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.output import Output
from prompt_toolkit.output.defaults import create_output
from prompt_toolkit.shortcuts import CompleteStyle
from prompt_toolkit.styles import Style

from .context import ContextSnapshot
from .protocol import (
    AgentEventType,
    ContextCompactedEvent,
    ItemCompletedEvent,
    ItemDeltaEvent,
    ItemStartedEvent,
    ModelStartedEvent,
    ProviderRetryEvent,
    TurnErrorEvent,
    TurnResumedEvent,
)


@dataclass(frozen=True)
class SlashCommand:
    name: str
    description: str
    edit_arguments: bool = False


@dataclass(frozen=True)
class SelectionOption:
    value: str
    description: str


class SlashCommandCompleter(Completer):
    def __init__(self, commands: Iterable[SlashCommand]) -> None:
        self.commands = tuple(commands)

    def get_completions(
        self,
        document: Document,
        complete_event: CompleteEvent,
    ) -> Iterable[Completion]:
        prefix = document.text_before_cursor
        if document.text_after_cursor or not prefix.startswith("/") or any(c.isspace() for c in prefix):
            return
        lowered = prefix.lower()
        for command in self.commands:
            command_name = command.name.lower()
            if command_name.startswith(lowered) and command.name != prefix:
                yield Completion(
                    command.name,
                    start_position=-len(prefix),
                    display=command.name,
                    display_meta=command.description,
                )


class SelectionCompleter(Completer):
    def __init__(
        self,
        options: Iterable[SelectionOption],
        *,
        current_value: str | None = None,
    ) -> None:
        option_list = tuple(options)
        self.options = tuple(
            sorted(option_list, key=lambda option: option.value != current_value)
        )
        self.current_value = current_value

    def get_completions(
        self,
        document: Document,
        complete_event: CompleteEvent,
    ) -> Iterable[Completion]:
        prefix = document.text_before_cursor.lower()
        for option in self.options:
            if prefix and not option.value.lower().startswith(prefix):
                continue
            marker = "current | " if option.value == self.current_value else ""
            yield Completion(
                option.value,
                start_position=-len(prefix),
                display=option.value,
                display_meta=marker + option.description,
            )


TERMINAL_STYLE = Style.from_dict(
    {
        "bottom-toolbar": "bg:#262626 #bcbcbc",
        "bottom-toolbar.label": "bg:#262626 #87afff bold",
        "bottom-toolbar.model": "bg:#262626 #afff87 bold",
        "bottom-toolbar.mode": "bg:#262626 #87d7ff bold",
        "bottom-toolbar.pending": "bg:#262626 #ffaf5f bold",
        "bottom-toolbar.hint": "bg:#262626 #8a8a8a",
        "completion-menu.completion": "bg:#303030 #eeeeee",
        "completion-menu.completion.current": "bg:#5f5faf #ffffff bold",
        "completion-menu.meta.completion": "bg:#303030 #a8a8a8",
        "completion-menu.meta.completion.current": "bg:#5f5faf #ffffff",
    }
)


class LineEditor:
    def __init__(
        self,
        history_path: str | Path,
        *,
        commands: Iterable[SlashCommand],
        status_provider: Callable[[], AnyFormattedText] | None = None,
        prompt_session: Any | None = None,
        selection_session: Any | None = None,
    ) -> None:
        command_list = tuple(commands)
        self.history_path = Path(history_path)
        self.status_provider = status_provider
        self.selection_session = selection_session
        self.supports_interactive_selection = selection_session is not None or (
            sys.stdin.isatty() and sys.stdout.isatty()
        )
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.touch(mode=0o600, exist_ok=True)
        self._secure_history()
        self.session = prompt_session or PromptSession(
            history=FileHistory(str(self.history_path)),
            completer=SlashCommandCompleter(command_list),
            complete_while_typing=True,
            complete_style=CompleteStyle.COLUMN,
            reserve_space_for_menu=max(10, len(command_list) + 2),
            enable_history_search=False,
            key_bindings=_completion_key_bindings(command_list),
            style=TERMINAL_STYLE,
            output=_interactive_output(),
        )

    def __enter__(self) -> LineEditor:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def start(self) -> None:
        self._secure_history()

    def read(self, prompt: str) -> str:
        try:
            return self.session.prompt(
                prompt,
                bottom_toolbar=self.status_provider,
            )
        finally:
            self._secure_history()

    def select(
        self,
        prompt: str,
        options: Iterable[SelectionOption],
        *,
        current_value: str | None = None,
    ) -> str | None:
        option_list = tuple(options)
        if not option_list or not self.supports_interactive_selection:
            return None
        session = self.selection_session or PromptSession(output=_interactive_output())
        try:
            return session.prompt(
                prompt,
                completer=SelectionCompleter(
                    option_list,
                    current_value=current_value,
                ),
                complete_while_typing=True,
                complete_style=CompleteStyle.COLUMN,
                reserve_space_for_menu=max(4, len(option_list) + 1),
                key_bindings=_selection_key_bindings(
                    option.value for option in option_list
                ),
                style=TERMINAL_STYLE,
                pre_run=lambda: get_app().current_buffer.start_completion(
                    select_first=True
                ),
            )
        except (EOFError, KeyboardInterrupt):
            return None

    def close(self) -> None:
        self._secure_history()

    def _secure_history(self) -> None:
        if not self.history_path.exists():
            return
        try:
            os.chmod(self.history_path, 0o600)
        except OSError:
            pass


def format_context_status(
    snapshot: ContextSnapshot,
    *,
    provider_id: str | None = None,
    model_id: str | None = None,
    mode_id: str | None = None,
    permission_profile_id: str | None = None,
    sandbox_mode: str | None = None,
    pending: bool = False,
) -> list[tuple[str, str]]:
    percent = _format_percent(snapshot.estimated_tokens, snapshot.context_window_tokens)
    fragments: list[tuple[str, str]] = [("class:bottom-toolbar", " ")]
    if model_id:
        model_label = f"{provider_id}/{model_id}" if provider_id else model_id
        fragments.extend(
            [
                ("class:bottom-toolbar.label", "model "),
                ("class:bottom-toolbar.model", model_label),
                ("class:bottom-toolbar.hint", "  |  "),
            ]
        )
    if mode_id:
        fragments.extend(
            [
                ("class:bottom-toolbar.label", "mode "),
                ("class:bottom-toolbar.mode", mode_id),
                ("class:bottom-toolbar.hint", "  |  "),
            ]
        )
    if permission_profile_id:
        fragments.extend(
            [
                ("class:bottom-toolbar.label", "permissions "),
                ("class:bottom-toolbar.mode", permission_profile_id),
                ("class:bottom-toolbar.hint", "  |  "),
            ]
        )
    if sandbox_mode:
        fragments.extend(
            [
                ("class:bottom-toolbar.label", "sandbox "),
                ("class:bottom-toolbar.mode", sandbox_mode),
                ("class:bottom-toolbar.hint", "  |  "),
            ]
        )
    fragments.extend(
        [
        ("class:bottom-toolbar.label", "context "),
        (
            "class:bottom-toolbar",
            f"{percent}  ~{_format_tokens(snapshot.estimated_tokens)}/"
            f"{_format_tokens(snapshot.context_window_tokens)}",
        ),
        ]
    )
    if pending:
        fragments.append(("class:bottom-toolbar.pending", "  pending turn"))
    fragments.extend(
        [
            (
                "class:bottom-toolbar.hint",
                "  |  / commands  |  Up/Down select  |  Enter run ",
            ),
        ]
    )
    return fragments


def render_context_usage(
    snapshot: ContextSnapshot,
    *,
    last_provider_input: int = 0,
    width: int = 48,
    color: bool = True,
) -> str:
    if width < 10:
        raise ValueError("context bar width must be at least 10")
    breakdown = snapshot.breakdown
    rows = [
        ("System prompt", breakdown.system_prompt_tokens, "90"),
        ("Tool definitions", breakdown.tool_definition_tokens, "35"),
        ("Project rules", breakdown.project_rules_tokens, "32"),
        ("Project memory", breakdown.project_memory_tokens, "34"),
        ("Skill catalog", breakdown.skill_catalog_tokens, "35"),
        ("Loaded skills", breakdown.skill_body_tokens, "36"),
        ("Conversation summary", breakdown.summary_tokens, "36"),
        ("Conversation", breakdown.conversation_tokens, "33"),
        ("Protocol overhead", breakdown.protocol_tokens, "34"),
    ]
    percent = _format_percent(snapshot.estimated_tokens, snapshot.context_window_tokens)
    usage = (
        f"~{_format_tokens(snapshot.estimated_tokens)} / "
        f"{_format_tokens(snapshot.context_window_tokens)} tokens"
    )
    lines = [
        "Context Usage",
        f"  {percent} full".ljust(width + 3 - len(usage)) + usage,
        "  [" + _context_bar(rows, snapshot.context_window_tokens, width, color) + "]",
        "",
    ]
    for label, tokens, ansi_color in rows:
        marker = _paint("#", ansi_color, color)
        lines.append(f"  {marker} {label:<22}{_format_tokens(tokens):>10}")
    lines.extend(
        [
            "",
            f"  {'Input budget':<24}{_format_tokens(snapshot.input_budget):>10}",
            f"  {'Reserved output':<24}{_format_tokens(snapshot.reserve_output_tokens):>10}",
            f"  {'Last provider input':<24}{_format_tokens(last_provider_input):>10}",
            f"  Messages: {snapshot.active_messages} active, "
            f"{snapshot.summarized_messages} summarized",
        ]
    )
    if snapshot.project_memories:
        lines.append("  Project memory (turn snapshot):")
        lines.extend(f"    - {note.text}" for note in snapshot.project_memories)
    return "\n".join(lines)


class StreamRenderer:
    def __init__(
        self,
        *,
        output: TextIO = sys.stdout,
        status_output: TextIO = sys.stderr,
        answer_prefix: str = "assistant> ",
        show_thinking: bool = False,
        hide_plan_protocol: bool = False,
    ) -> None:
        self.output = output
        self.status_output = status_output
        self.answer_prefix = answer_prefix
        self.show_thinking = show_thinking
        self.hide_plan_protocol = hide_plan_protocol
        self._line_open = False
        self._mode: str | None = None
        self._model_content_seen = False
        self._reasoning_status_seen = False
        self._plan_filter = _PlanProtocolFilter() if hide_plan_protocol else None

    def handle(self, event: AgentEventType) -> None:
        if isinstance(event, ModelStartedEvent):
            self._close_line()
            self._mode = None
            self._model_content_seen = False
            self._reasoning_status_seen = False
            if self.hide_plan_protocol:
                self._plan_filter = _PlanProtocolFilter()
        elif isinstance(event, ItemDeltaEvent) and event.item_type == "reasoning":
            if self.show_thinking:
                self._write_delta("reasoning", "thinking> ", event.delta)
            elif not self._reasoning_status_seen:
                self._status("thinking...")
                self._reasoning_status_seen = True
        elif isinstance(event, ItemDeltaEvent) and event.item_type == "assistant_message":
            text = (
                self._plan_filter.feed(event.delta)
                if self._plan_filter is not None
                else event.delta
            )
            if text:
                self._model_content_seen = True
                self._write_delta("content", self.answer_prefix, text)
        elif isinstance(event, ItemStartedEvent) and event.item_type == "tool_call":
            self._close_line()
            arguments = _short_json(event.data.get("arguments", {}))
            self._status(
                f"tool> {event.data.get('name', 'tool')} {arguments}".rstrip()
            )
        elif isinstance(event, ItemCompletedEvent) and event.item_type == "tool_call":
            self._close_line()
            status = str(event.data.get("status") or "completed")
            duration = event.data.get("duration_ms")
            suffix = f" ({duration} ms)" if duration is not None else ""
            self._status(
                f"tool< {event.data.get('name', 'tool')} {status}{suffix}".rstrip()
            )
        elif isinstance(event, ProviderRetryEvent):
            self._close_line()
            self._status(
                f"retry> attempt {event.attempt} in {event.delay_seconds}s: {event.error}"
            )
        elif isinstance(event, ContextCompactedEvent):
            self._close_line()
            self._status(
                "context> compacted "
                f"{event.snapshot.get('compacted_messages', 0)} messages; "
                f"estimated {event.snapshot.get('estimated_tokens', 0)}/"
                f"{event.snapshot.get('input_budget', 0)} tokens"
            )
        elif isinstance(event, TurnResumedEvent):
            self._status(f"retry> resuming model step {event.step}")
        elif isinstance(event, TurnErrorEvent):
            self._close_line()
            self._status(f"error> {event.error}")

    def finish(self, fallback_answer: str) -> None:
        if self._plan_filter is not None:
            remaining = self._plan_filter.finish()
            if remaining:
                self._model_content_seen = True
                self._write_delta("content", self.answer_prefix, remaining)
        if not self._model_content_seen and fallback_answer:
            self._write_delta("content", self.answer_prefix, fallback_answer)
        self._close_line()

    def _write_delta(self, mode: str, prefix: str, text: str) -> None:
        if self._mode != mode:
            self._close_line()
            self.output.write(prefix)
            self._line_open = True
            self._mode = mode
        self.output.write(text)
        self.output.flush()

    def _close_line(self) -> None:
        if self._line_open:
            self.output.write("\n")
            self.output.flush()
        self._line_open = False
        self._mode = None

    def _status(self, text: str) -> None:
        self.status_output.write(text + "\n")
        self.status_output.flush()


class _PlanProtocolFilter:
    start_tag = "<proposed_plan>"
    end_tag = "</proposed_plan>"

    def __init__(self) -> None:
        self._state = "searching"
        self._buffer = ""
        self._content_started = False

    def feed(self, text: str) -> str:
        if not text or self._state == "ended":
            return ""
        if self._state == "tagged":
            return self._feed_tagged(text)

        self._buffer += text
        start_index = self._buffer.find(self.start_tag)
        if start_index >= 0:
            output = self._buffer[:start_index]
            remainder = self._buffer[start_index + len(self.start_tag) :]
            self._state = "tagged"
            self._buffer = ""
            return output + self._feed_tagged(remainder)

        retained = _partial_tag_suffix_length(self._buffer, self.start_tag)
        if retained == 0:
            output = self._buffer
            self._buffer = ""
            return output
        output = self._buffer[:-retained]
        self._buffer = self._buffer[-retained:]
        return output

    def finish(self) -> str:
        if self._state == "searching":
            output = self._buffer
            self._buffer = ""
            return output
        if self._state == "tagged":
            output = self._buffer
            self._buffer = ""
            return output
        return ""

    def _feed_tagged(self, text: str) -> str:
        if not self._content_started:
            text = text.lstrip()
            if not text:
                return ""
            self._content_started = True

        self._buffer += text
        end_index = self._buffer.find(self.end_tag)
        if end_index >= 0:
            output = self._buffer[:end_index].rstrip()
            self._buffer = ""
            self._state = "ended"
            return output

        retained = _partial_tag_suffix_length(self._buffer, self.end_tag)
        if retained == 0:
            output = self._buffer
            self._buffer = ""
            return output
        output = self._buffer[:-retained]
        self._buffer = self._buffer[-retained:]
        return output


def _partial_tag_suffix_length(text: str, tag: str) -> int:
    maximum = min(len(text), len(tag) - 1)
    for length in range(maximum, 0, -1):
        if text.endswith(tag[:length]):
            return length
    return 0


def _completion_key_bindings(commands: Iterable[SlashCommand]) -> KeyBindings:
    bindings = KeyBindings()
    catalog = {command.name: command for command in commands}

    def accept(buffer: Any) -> bool:
        state = buffer.complete_state
        completion = state.current_completion or state.completions[0]
        buffer.apply_completion(completion)
        if catalog[completion.text].edit_arguments:
            buffer.insert_text(" ")
            return False
        return True

    def slash_menu_active() -> bool:
        buffer = get_app().current_buffer
        state = buffer.complete_state
        return bool(
            buffer.document.text_before_cursor.startswith("/")
            and state
            and state.completions
        )

    slash_menu = Condition(slash_menu_active)

    @bindings.add("up", filter=slash_menu)
    def select_previous_command(event: Any) -> None:
        buffer = event.app.current_buffer
        state = buffer.complete_state
        if state.current_completion is None:
            buffer.go_to_completion(len(state.completions) - 1)
        else:
            buffer.complete_previous()

    @bindings.add("down", filter=slash_menu)
    def select_next_command(event: Any) -> None:
        buffer = event.app.current_buffer
        state = buffer.complete_state
        if state.current_completion is None:
            buffer.go_to_completion(0)
        else:
            buffer.complete_next()

    @bindings.add("enter", filter=slash_menu)
    def run_selected_command(event: Any) -> None:
        buffer = event.app.current_buffer
        if accept(buffer):
            buffer.validate_and_handle()

    @bindings.add("escape", filter=slash_menu)
    def dismiss_menu(event: Any) -> None:
        event.app.current_buffer.cancel_completion()

    @bindings.add("tab")
    def accept_completion_or_command(event: Any) -> None:
        buffer = event.app.current_buffer
        completion_state = buffer.complete_state
        if completion_state and completion_state.completions:
            accept(buffer)
            return
        document = buffer.document
        if (
            document.cursor_position == len(document.text)
            and document.text in catalog
        ):
            if catalog[document.text].edit_arguments:
                buffer.insert_text(" ")
            else:
                buffer.validate_and_handle()
            return
        if document.text_before_cursor.startswith("/"):
            buffer.start_completion(select_first=False)

    @bindings.add("s-tab")
    def select_previous_completion(event: Any) -> None:
        buffer = event.app.current_buffer
        if buffer.complete_state:
            buffer.complete_previous()
        else:
            buffer.start_completion(select_first=True)

    return bindings


def _selection_key_bindings(values: Iterable[str]) -> KeyBindings:
    bindings = KeyBindings()
    allowed_values = set(values)

    @bindings.add("up")
    def select_previous(event: Any) -> None:
        buffer = event.app.current_buffer
        if buffer.complete_state:
            buffer.complete_previous()
        else:
            buffer.start_completion(select_first=True)

    @bindings.add("down")
    def select_next(event: Any) -> None:
        buffer = event.app.current_buffer
        if buffer.complete_state:
            buffer.complete_next()
        else:
            buffer.start_completion(select_first=True)

    @bindings.add("enter")
    def confirm_selection(event: Any) -> None:
        buffer = event.app.current_buffer
        completion_state = buffer.complete_state
        if completion_state and completion_state.completions:
            completion = (
                completion_state.current_completion
                or completion_state.completions[0]
            )
            event.app.exit(result=completion.text)
            return
        if buffer.text in allowed_values:
            event.app.exit(result=buffer.text)
            return
        buffer.start_completion(select_first=True)

    @bindings.add("escape")
    def cancel_selection(event: Any) -> None:
        event.app.exit(result=None)

    return bindings


def _interactive_output() -> Output | None:
    if sys.stdin.isatty() and sys.stdout.isatty():
        return create_output(stdout=sys.stdout)
    return None


def _context_bar(
    rows: list[tuple[str, int, str]],
    context_window_tokens: int,
    width: int,
    color: bool,
) -> str:
    parts: list[str] = []
    remaining = width
    for _, tokens, ansi_color in rows:
        if tokens <= 0 or remaining <= 0:
            continue
        columns = round(tokens / context_window_tokens * width)
        columns = min(remaining, max(1, columns))
        parts.append(_paint("#" * columns, ansi_color, color))
        remaining -= columns
    parts.append(_paint("-" * remaining, "90", color))
    return "".join(parts)


def _paint(text: str, ansi_color: str, enabled: bool) -> str:
    if not enabled:
        return text
    return f"\033[{ansi_color}m{text}\033[0m"


def _format_tokens(tokens: int) -> str:
    if tokens >= 1_000_000:
        return _trim_decimal(tokens / 1_000_000) + "M"
    if tokens >= 1_000:
        return _trim_decimal(tokens / 1_000) + "K"
    return str(tokens)


def _format_percent(used: int, limit: int) -> str:
    percent = used / limit * 100
    if 0 < percent < 1:
        return f"{percent:.1f}%"
    return f"{round(percent)}%"


def _trim_decimal(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def _short_json(value: Any, max_chars: int = 240) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...[truncated]"
