import inspect
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import anthropic
import httpx2
import pytest

from colors_of_meaning.domain.model.book_specification import (
    BeatBrief,
    BookSpecification,
    ToneTarget,
)
from colors_of_meaning.domain.model.generated_book import GeneratedChapter, TokenUsage
from colors_of_meaning.domain.service.text_generator import GenerationError
from colors_of_meaning.infrastructure.generation.anthropic_text_generator_adapter import (
    AnthropicTextGeneratorAdapter,
    _OutlineSchema,
    create_anthropic_text_generator,
)
from colors_of_meaning.shared.correlation_id import correlation_id_scope
from colors_of_meaning.shared.synesthetic_config import GenerationConfig

_MODULE = "colors_of_meaning.infrastructure.generation.anthropic_text_generator_adapter"
_FIXTURE_MODEL = "claude-fixture-model"
_SERVED_MODEL = "claude-fixture-model-20270101"
_REQUEST_ID = "req_fixture"
_CONFIG = GenerationConfig(model=_FIXTURE_MODEL)
_SPEC = BookSpecification(summary="A quiet town.", num_beats=2, words_per_beat=300)
_TONED_SPEC = BookSpecification(
    summary="A quiet town.",
    num_beats=2,
    words_per_beat=300,
    tone="sombre",
    beat_tone_targets=[ToneTarget(lightness=20.0), ToneTarget(lightness=70.0)],
)

Block = Dict[str, Any]
Event = Tuple[str, Dict[str, Any]]
Reply = Callable[[httpx2.Request], httpx2.Response]


def _usage(
    input_tokens: int = 10,
    output_tokens: int = 50,
    cache_creation_input_tokens: Optional[int] = 0,
    cache_read_input_tokens: Optional[int] = 0,
) -> Dict[str, Optional[int]]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_creation_input_tokens": cache_creation_input_tokens,
        "cache_read_input_tokens": cache_read_input_tokens,
    }


def _text(text: str) -> Block:
    return {"type": "text", "text": text}


def _thinking(thinking: str = "Weighing the scene.") -> Block:
    return {"type": "thinking", "thinking": thinking, "signature": "fixture-signature"}


def _beat(title: str = "Opening", synopsis: str = "A calm morning.") -> Dict[str, Any]:
    return {"title": title, "synopsis": synopsis}


def _message_body(blocks: Sequence[Block], stop_reason: Optional[str], usage: Dict[str, Optional[int]]) -> Block:
    return {
        "id": "msg_fixture",
        "type": "message",
        "role": "assistant",
        "model": _SERVED_MODEL,
        "content": list(blocks),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage,
    }


_EMPTY_BLOCKS: Dict[str, Block] = {
    "text": {"type": "text", "text": ""},
    "thinking": {"type": "thinking", "thinking": "", "signature": ""},
}


def _block_deltas(block: Block) -> List[Block]:
    if block["type"] == "text":
        return [{"type": "text_delta", "text": block["text"]}]
    return [
        {"type": "thinking_delta", "thinking": block["thinking"]},
        {"type": "signature_delta", "signature": block["signature"]},
    ]


def _block_events(index: int, block: Block) -> List[Event]:
    start = (
        "content_block_start",
        {"type": "content_block_start", "index": index, "content_block": _EMPTY_BLOCKS[block["type"]]},
    )
    deltas = [
        ("content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta})
        for delta in _block_deltas(block)
    ]
    return [start, *deltas, ("content_block_stop", {"type": "content_block_stop", "index": index})]


def _message_start(usage: Dict[str, Optional[int]]) -> Event:
    opening_usage = {**usage, "output_tokens": 1}
    return ("message_start", {"type": "message_start", "message": _message_body([], None, opening_usage)})


def _message_end(stop_reason: Optional[str], usage: Dict[str, Optional[int]]) -> List[Event]:
    if stop_reason is None:
        return []
    delta = {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": usage["output_tokens"]},
    }
    return [("message_delta", delta), ("message_stop", {"type": "message_stop"})]


def _stream_events(blocks: Sequence[Block], stop_reason: Optional[str], usage: Dict[str, Optional[int]]) -> List[Event]:
    events = [_message_start(usage)]
    for index, block in enumerate(blocks):
        events.extend(_block_events(index, block))
    return events + _message_end(stop_reason, usage)


def _server_sent_events(events: Sequence[Event]) -> bytes:
    return "".join(f"event: {name}\ndata: {json.dumps(body)}\n\n" for name, body in events).encode()


def _message_reply(
    blocks: Sequence[Block] = (_text("Chapter text."),),
    stop_reason: Optional[str] = "end_turn",
    usage: Optional[Dict[str, Optional[int]]] = None,
) -> Reply:
    reply_usage = usage if usage is not None else _usage()

    def reply(request: httpx2.Request) -> httpx2.Response:
        if json.loads(request.content).get("stream"):
            events = _server_sent_events(_stream_events(blocks, stop_reason, reply_usage))
            headers = {"content-type": "text/event-stream", "request-id": _REQUEST_ID}
            return httpx2.Response(200, headers=headers, content=events)
        return httpx2.Response(
            200, headers={"request-id": _REQUEST_ID}, json=_message_body(blocks, stop_reason, reply_usage)
        )

    return reply


def _outline_reply(
    beats: Sequence[Dict[str, Any]] = (_beat(),),
    stop_reason: Optional[str] = "end_turn",
    usage: Optional[Dict[str, Optional[int]]] = None,
) -> Reply:
    return _message_reply([_text(json.dumps({"beats": list(beats)}))], stop_reason, usage)


def _status_reply(status: int, error_type: Any = "api_error", message: Any = "Something failed.") -> Reply:
    def reply(request: httpx2.Request) -> httpx2.Response:
        body = {"type": "error", "error": {"type": error_type, "message": message}}
        return httpx2.Response(status, headers={"request-id": _REQUEST_ID}, json=body)

    return reply


def _html_reply(status: int) -> Reply:
    def reply(request: httpx2.Request) -> httpx2.Response:
        headers = {"content-type": "text/html", "request-id": _REQUEST_ID}
        return httpx2.Response(status, headers=headers, content=b"<html>\n<body>Bad gateway</body>\n</html>\n")

    return reply


def _stream_error_reply(error_type: Any, message: Any) -> Reply:
    def reply(request: httpx2.Request) -> httpx2.Response:
        error = ("error", {"type": "error", "error": {"type": error_type, "message": message}})
        events = _server_sent_events([_message_start(_usage(input_tokens=900)), error])
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream", "request-id": _REQUEST_ID}, content=events
        )

    return reply


def _dropped_stream_reply(request: httpx2.Request) -> httpx2.Response:
    def chunks() -> Iterator[bytes]:
        yield _server_sent_events([_message_start(_usage())])
        raise httpx2.ReadError("connection reset", request=request)

    return httpx2.Response(
        200, headers={"content-type": "text/event-stream", "request-id": _REQUEST_ID}, content=chunks()
    )


def _refused_connection_reply(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("connection refused", request=request)


class _RecordingServer:
    def __init__(self, *replies: Reply) -> None:
        self._replies = replies
        self.requests: List[Dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        return self._replies[len(self.requests) - 1](request)


def _client(server: _RecordingServer) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key="test-key",
        base_url="http://fixture.invalid",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(server)),
    )


def _adapter(server: _RecordingServer, config: GenerationConfig = _CONFIG) -> AnthropicTextGeneratorAdapter:
    return AnthropicTextGeneratorAdapter(config, client=_client(server))


def _failing_credentials(error: anthropic.AnthropicError) -> Callable[..., Any]:
    def provide_token(*, force_refresh: bool = False) -> Any:
        raise error

    return provide_token


def _adapter_with_credentials(
    server: _RecordingServer, error: anthropic.AnthropicError
) -> AnthropicTextGeneratorAdapter:
    client = anthropic.Anthropic(
        credentials=_failing_credentials(error),
        base_url="http://fixture.invalid",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(server)),
    )
    return AnthropicTextGeneratorAdapter(_CONFIG, client=client)


def _anthropic_variables() -> List[str]:
    return [name for name in os.environ if name.startswith("ANTHROPIC_")]


def _without_anthropic_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _anthropic_variables():
        monkeypatch.delenv(name)


def _isolated_from_credentials(monkeypatch: pytest.MonkeyPatch, home: Path, **variables: str) -> None:
    _without_anthropic_environment(monkeypatch)
    monkeypatch.setenv("HOME", str(home))
    for name, value in variables.items():
        monkeypatch.setenv(name, value)


def _credential_failures(caplog: pytest.LogCaptureFixture) -> List[Tuple[str, str, str]]:
    return [
        (record.levelname, vars(record)["correlation_id"], vars(record)["reason"])
        for record in caplog.records
        if record.getMessage() == "Anthropic credentials unavailable"
    ]


def _call_records(caplog: pytest.LogCaptureFixture) -> List[logging.LogRecord]:
    return [record for record in caplog.records if record.getMessage() == "Anthropic call finished"]


def _brief(target_tone: Optional[ToneTarget] = None) -> BeatBrief:
    return BeatBrief(index=0, title="Opening", synopsis="A calm morning.", target_tone=target_tone)


def _write_prose(
    adapter: AnthropicTextGeneratorAdapter,
    brief: BeatBrief,
    corrective_note: Optional[str] = None,
    chapters: Sequence[GeneratedChapter] = (),
) -> str:
    return adapter.generate_beat_prose(brief, tuple(chapters), corrective_note)


def _chapter(index: int, title: str, prose: str) -> GeneratedChapter:
    return GeneratedChapter(brief=BeatBrief(index=index, title=title, synopsis="s"), prose=prose)


_OPENING = _chapter(0, "Opening", "First prose.")
_TURN = _chapter(1, "Turn", "Second prose.")


def _write_three_chapters(server: _RecordingServer) -> None:
    adapter = _adapter(server)
    _write_prose(adapter, BeatBrief(index=0, title="Opening", synopsis="s"))
    _write_prose(adapter, BeatBrief(index=1, title="Turn", synopsis="s"), chapters=[_OPENING])
    _write_prose(adapter, BeatBrief(index=2, title="Close", synopsis="s"), chapters=[_OPENING, _TURN])


def _content(request: Dict[str, Any]) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = request["messages"][0]["content"]
    return content


def _without_cache_control(blocks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{key: value for key, value in block.items() if key != "cache_control"} for block in blocks]


def _before_instruction(request: Dict[str, Any]) -> str:
    return json.dumps({**request, "messages": [{**request["messages"][0], "content": _content(request)[:-1]}]})


def _user_text(request: Dict[str, Any]) -> str:
    instruction: str = _content(request)[-1]["text"]
    return instruction


def _system_text(request: Dict[str, Any]) -> str:
    text: str = request["system"][0]["text"]
    return text


class TestOutlineRequest:
    def test_should_request_the_configured_model(self) -> None:
        server = _RecordingServer(_outline_reply())

        _adapter(server).generate_outline(_SPEC)

        assert server.requests[0]["model"] == _FIXTURE_MODEL

    def test_should_request_adaptive_thinking(self) -> None:
        server = _RecordingServer(_outline_reply())

        _adapter(server).generate_outline(_SPEC)

        assert server.requests[0]["thinking"] == {"type": "adaptive"}

    def test_should_request_high_effort(self) -> None:
        server = _RecordingServer(_outline_reply())

        _adapter(server).generate_outline(_SPEC)

        assert server.requests[0]["output_config"]["effort"] == "high"

    def test_should_request_the_configured_effort_when_effort_is_not_the_default(self) -> None:
        server = _RecordingServer(_outline_reply())

        _adapter(server, GenerationConfig(model=_FIXTURE_MODEL, effort="max")).generate_outline(_SPEC)

        assert server.requests[0]["output_config"]["effort"] == "max"

    def test_should_request_the_configured_outline_token_limit(self) -> None:
        server = _RecordingServer(_outline_reply())

        _adapter(server, GenerationConfig(model=_FIXTURE_MODEL, outline_max_tokens=999)).generate_outline(_SPEC)

        assert server.requests[0]["max_tokens"] == 999

    def test_should_request_the_structured_outline_schema(self) -> None:
        server = _RecordingServer(_outline_reply())

        _adapter(server).generate_outline(_SPEC)

        assert server.requests[0]["output_config"]["format"] == {
            "type": "json_schema",
            "schema": anthropic.transform_schema(_OutlineSchema),
        }

    def test_should_send_no_cache_breakpoint_with_the_outline(self) -> None:
        server = _RecordingServer(_outline_reply())

        _adapter(server).generate_outline(_SPEC)

        assert '"cache_control"' not in json.dumps(server.requests[0])

    def test_should_return_beat_briefs_from_the_structured_output(self) -> None:
        server = _RecordingServer(_outline_reply([_beat("Opening", "A calm morning.")]))

        outline = _adapter(server).generate_outline(_SPEC)

        assert outline[0].title == "Opening"

    def test_should_attach_tone_targets_to_the_briefs(self) -> None:
        server = _RecordingServer(_outline_reply([_beat(), _beat("Turn")]))

        outline = _adapter(server).generate_outline(_TONED_SPEC)

        assert outline[0].target_tone == ToneTarget(lightness=20.0)

    def test_should_attach_the_tone_target_of_its_position_to_a_later_brief(self) -> None:
        server = _RecordingServer(_outline_reply([_beat(), _beat("Turn")]))

        outline = _adapter(server).generate_outline(_TONED_SPEC)

        assert outline[1].target_tone == _TONED_SPEC.tone_target_for(1)


class TestProseRequest:
    def test_should_return_the_streamed_message_text(self) -> None:
        server = _RecordingServer(_message_reply([_text("Chapter prose.")]))

        prose = _write_prose(_adapter(server), _brief())

        assert prose == "Chapter prose."

    def test_should_stream_prose_with_the_configured_model(self) -> None:
        server = _RecordingServer(_message_reply())

        _write_prose(_adapter(server), _brief())

        assert (server.requests[0]["stream"], server.requests[0]["model"]) == (True, _FIXTURE_MODEL)

    def test_should_stream_prose_with_adaptive_thinking(self) -> None:
        server = _RecordingServer(_message_reply())

        _write_prose(_adapter(server), _brief())

        assert server.requests[0]["thinking"] == {"type": "adaptive"}

    def test_should_stream_prose_with_the_configured_effort_when_effort_is_not_the_default(self) -> None:
        server = _RecordingServer(_message_reply())

        _write_prose(_adapter(server, GenerationConfig(model=_FIXTURE_MODEL, effort="low")), _brief())

        assert server.requests[0]["output_config"] == {"effort": "low"}

    def test_should_stream_prose_with_the_configured_prose_token_limit(self) -> None:
        server = _RecordingServer(_message_reply())

        _write_prose(_adapter(server, GenerationConfig(model=_FIXTURE_MODEL, prose_max_tokens=1234)), _brief())

        assert server.requests[0]["max_tokens"] == 1234

    def test_should_prompt_cache_the_bible_system_block(self) -> None:
        server = _RecordingServer(_outline_reply(), _message_reply())
        adapter = _adapter(server)
        adapter.generate_outline(_SPEC)

        _write_prose(adapter, _brief())

        assert server.requests[1]["system"][0]["cache_control"] == {"type": "ephemeral"}

    def test_should_carry_the_outline_into_the_cached_bible(self) -> None:
        server = _RecordingServer(_outline_reply(), _message_reply())
        adapter = _adapter(server)
        adapter.generate_outline(_SPEC)

        _write_prose(adapter, _brief())

        assert "OUTLINE" in _system_text(server.requests[1])

    def test_should_number_the_first_beat_one_in_the_bible(self) -> None:
        server = _RecordingServer(_outline_reply([_beat("Opening", "A calm morning.")]), _message_reply())
        adapter = _adapter(server)
        adapter.generate_outline(_SPEC)

        _write_prose(adapter, _brief())

        assert "\n1. Opening: A calm morning." in _system_text(server.requests[1])

    def test_should_ask_for_chapter_one_when_writing_the_first_beat(self) -> None:
        server = _RecordingServer(_message_reply())

        _write_prose(_adapter(server), _brief())

        assert 'Write chapter 1, titled "Opening".' in _user_text(server.requests[0])

    def test_should_ask_for_the_specifications_word_count_once_the_outline_is_planned(self) -> None:
        server = _RecordingServer(_outline_reply(), _message_reply())
        adapter = _adapter(server)

        adapter.generate_outline(_SPEC)
        _write_prose(adapter, _brief())

        assert "Write approximately 300 words" in _user_text(server.requests[1])

    def test_should_include_the_corrective_note_in_the_prompt(self) -> None:
        server = _RecordingServer(_message_reply())

        _write_prose(_adapter(server), _brief(), corrective_note="stay sombre")

        assert "stay sombre" in _user_text(server.requests[0])

    def test_should_send_the_first_chapter_request_as_one_uncached_instruction_block(self) -> None:
        server = _RecordingServer(_message_reply())

        _write_prose(_adapter(server), _brief())

        assert [sorted(block) for block in _content(server.requests[0])] == [["text", "type"]]

    def test_should_include_target_tone_guidance_in_the_prompt(self) -> None:
        server = _RecordingServer(_message_reply())

        _write_prose(_adapter(server), _brief(ToneTarget(lightness=15.0)))

        assert "tone signature — lightness 15.0" in _user_text(server.requests[0])

    def test_should_extract_text_skipping_non_text_blocks(self) -> None:
        server = _RecordingServer(_message_reply([_thinking(), _text("Real prose.")]))

        prose = _write_prose(_adapter(server), _brief())

        assert prose == "Real prose."


class TestTokenAccounting:
    def test_should_accumulate_tokens_across_outline_and_prose(self) -> None:
        server = _RecordingServer(
            _outline_reply(usage=_usage(input_tokens=5, output_tokens=20)),
            _message_reply(usage=_usage(input_tokens=10, output_tokens=50)),
        )
        adapter = _adapter(server)
        adapter.generate_outline(_SPEC)
        _write_prose(adapter, _brief())

        assert adapter.consumed_tokens().total_tokens == 85


class TestRefusalAndErrors:
    def test_should_raise_when_the_outline_is_refused(self) -> None:
        server = _RecordingServer(_outline_reply(stop_reason="refusal"))

        with pytest.raises(GenerationError):
            _adapter(server).generate_outline(_SPEC)

    def test_should_raise_when_prose_is_refused(self) -> None:
        server = _RecordingServer(_message_reply(stop_reason="refusal"))

        with pytest.raises(GenerationError):
            _write_prose(_adapter(server), _brief())

    def test_should_raise_when_the_outline_has_no_text(self) -> None:
        server = _RecordingServer(_message_reply([_thinking()]))

        with pytest.raises(GenerationError):
            _adapter(server).generate_outline(_SPEC)

    def test_should_raise_when_prose_has_no_text_content(self) -> None:
        server = _RecordingServer(_message_reply([_thinking()]))

        with pytest.raises(GenerationError):
            _write_prose(_adapter(server), _brief())

    @pytest.mark.parametrize("status", [429, 500, 529])
    def test_should_map_an_error_status_to_generation_error_when_the_outline_is_requested(self, status: int) -> None:
        server = _RecordingServer(_status_reply(status))

        with pytest.raises(GenerationError) as raised:
            _adapter(server).generate_outline(_SPEC)

        assert (
            str(raised.value)
            == f"the outline failed: HTTP {status} api_error: Something failed. (request {_REQUEST_ID})"
        )

    @pytest.mark.parametrize("status", [429, 500, 529])
    def test_should_map_an_error_status_to_generation_error_when_prose_is_requested(self, status: int) -> None:
        server = _RecordingServer(_status_reply(status))

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert (
            str(raised.value) == f"chapter 1 failed: HTTP {status} api_error: Something failed. (request {_REQUEST_ID})"
        )

    def test_should_map_a_refused_connection_to_generation_error(self) -> None:
        server = _RecordingServer(_refused_connection_reply)

        with pytest.raises(GenerationError):
            _write_prose(_adapter(server), _brief())


_NO_CREDENTIALS = "no Anthropic credentials: run `ant auth login`, or set ANTHROPIC_API_KEY"
_UNLOADABLE_PROFILE = (
    r"^Anthropic credentials could not be loaded: Config file not found at .*[^.]; "
    r"run `ant auth login`, or set ANTHROPIC_API_KEY$"
)
_FEDERATION = {
    "ANTHROPIC_FEDERATION_RULE_ID": "fdrl_fixture",
    "ANTHROPIC_ORGANIZATION_ID": "org_fixture",
    "ANTHROPIC_IDENTITY_TOKEN": "header.payload.signature",
}


class TestClientConstruction:
    def test_should_require_an_injected_client(self) -> None:
        client = inspect.signature(AnthropicTextGeneratorAdapter).parameters["client"]

        assert client.default is inspect.Parameter.empty

    @pytest.mark.parametrize(
        "variables",
        [
            {"ANTHROPIC_API_KEY": "test-key"},
            {"ANTHROPIC_AUTH_TOKEN": "test-token"},
            {"ANTHROPIC_CUSTOM_HEADERS": "X-Api-Key: gateway-key"},
            {"ANTHROPIC_CUSTOM_HEADERS": "authorization: Bearer gateway-token"},
            _FEDERATION,
        ],
        ids=["api_key", "auth_token", "gateway_key_header", "gateway_authorization_header", "workload_identity"],
    )
    def test_should_build_an_adapter_when_a_credential_is_present(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variables: Dict[str, str]
    ) -> None:
        _isolated_from_credentials(monkeypatch, tmp_path, **variables)

        assert isinstance(create_anthropic_text_generator(_CONFIG), AnthropicTextGeneratorAdapter)

    @pytest.mark.parametrize(
        "variables",
        [{}, {"ANTHROPIC_API_KEY": ""}, {"ANTHROPIC_CUSTOM_HEADERS": "X-Api-Key:"}],
        ids=["nothing", "empty_api_key", "empty_gateway_key_header"],
    )
    def test_should_fail_with_the_sign_in_hint_when_no_credential_is_present(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variables: Dict[str, str]
    ) -> None:
        _isolated_from_credentials(monkeypatch, tmp_path, **variables)

        with pytest.raises(GenerationError) as raised:
            create_anthropic_text_generator(_CONFIG)

        assert str(raised.value) == _NO_CREDENTIALS

    def test_should_keep_the_sdks_reason_when_the_profile_cannot_be_loaded(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _isolated_from_credentials(monkeypatch, tmp_path, ANTHROPIC_PROFILE="missing")

        with pytest.raises(GenerationError, match=_UNLOADABLE_PROFILE):
            create_anthropic_text_generator(_CONFIG)

    @pytest.mark.parametrize(
        "variables", [{}, {"ANTHROPIC_PROFILE": "missing"}], ids=["no_credentials", "unloadable_profile"]
    )
    def test_should_log_one_error_with_the_correlation_id_and_the_reason_when_the_credentials_are_unavailable(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        variables: Dict[str, str],
    ) -> None:
        _isolated_from_credentials(monkeypatch, tmp_path, **variables)

        with caplog.at_level(logging.ERROR, logger=_MODULE), correlation_id_scope("fixture-correlation-id"):
            with pytest.raises(GenerationError) as raised:
                create_anthropic_text_generator(_CONFIG)

        assert _credential_failures(caplog) == [("ERROR", "fixture-correlation-id", str(raised.value))]

    def test_should_build_the_adapter_on_the_client_it_checked_with_the_config_it_was_given(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _isolated_from_credentials(monkeypatch, tmp_path)
        checked, unchecked = _RecordingServer(_outline_reply()), _RecordingServer(_outline_reply())
        clients = iter([_client(checked), _client(unchecked)])
        monkeypatch.setattr(f"{_MODULE}.anthropic.Anthropic", lambda: next(clients))

        create_anthropic_text_generator(GenerationConfig(model="claude-factory-model")).generate_outline(_SPEC)

        assert ([request["model"] for request in checked.requests], unchecked.requests) == (
            ["claude-factory-model"],
            [],
        )

    def test_should_not_log_a_failure_when_a_credential_is_present(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _isolated_from_credentials(monkeypatch, tmp_path, ANTHROPIC_API_KEY="test-key")

        with caplog.at_level(logging.ERROR, logger=_MODULE):
            create_anthropic_text_generator(_CONFIG)

        assert _credential_failures(caplog) == []


_CAPPED_CONFIG = GenerationConfig(model=_FIXTURE_MODEL, outline_max_tokens=999, prose_max_tokens=1234)

_PROSE_STOP_REASONS = [
    (
        "max_tokens",
        "chapter 1 stopped at the max_tokens limit (generation.prose_max_tokens = 1234); raise it in the config",
    ),
    ("refusal", "chapter 1 was refused by the model's safety classifier"),
    ("pause_turn", "chapter 1 stopped with stop reason pause_turn"),
    ("stop_sequence", "chapter 1 stopped with stop reason stop_sequence"),
    ("tool_use", "chapter 1 stopped with stop reason tool_use"),
    ("model_context_window_exceeded", "chapter 1 stopped with stop reason model_context_window_exceeded"),
    ("schema_enforcement_failed", "chapter 1 stopped with stop reason schema_enforcement_failed"),
    (None, "chapter 1's response ended without a stop reason"),
]

_OUTLINE_STOP_REASONS = [
    (
        "max_tokens",
        "the outline stopped at the max_tokens limit (generation.outline_max_tokens = 999); raise it in the config",
    ),
    ("refusal", "the outline was refused by the model's safety classifier"),
    ("pause_turn", "the outline stopped with stop reason pause_turn"),
    ("stop_sequence", "the outline stopped with stop reason stop_sequence"),
    ("tool_use", "the outline stopped with stop reason tool_use"),
    ("model_context_window_exceeded", "the outline stopped with stop reason model_context_window_exceeded"),
    ("schema_enforcement_failed", "the outline stopped with stop reason schema_enforcement_failed"),
    (None, "the outline's response ended without a stop reason"),
]


class TestStopReasons:
    @pytest.mark.parametrize(("stop_reason", "reason"), _PROSE_STOP_REASONS)
    def test_should_fail_the_chapter_when_it_stops_for_any_reason_but_end_turn(
        self, stop_reason: Optional[str], reason: str
    ) -> None:
        server = _RecordingServer(_message_reply(stop_reason=stop_reason))

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server, _CAPPED_CONFIG), _brief())

        assert (str(raised.value), raised.value.stop_reason) == (f"{reason} (request {_REQUEST_ID})", stop_reason)

    @pytest.mark.parametrize(("stop_reason", "reason"), _OUTLINE_STOP_REASONS)
    def test_should_fail_the_outline_when_it_stops_for_any_reason_but_end_turn(
        self, stop_reason: Optional[str], reason: str
    ) -> None:
        server = _RecordingServer(_outline_reply(stop_reason=stop_reason))

        with pytest.raises(GenerationError) as raised:
            _adapter(server, _CAPPED_CONFIG).generate_outline(_SPEC)

        assert (str(raised.value), raised.value.stop_reason) == (f"{reason} (request {_REQUEST_ID})", stop_reason)

    @pytest.mark.parametrize(
        ("text", "stop_reason"),
        [
            ('{"beats": [{"title": "Open', "max_tokens"),
            ('{"beats": [],}', "schema_enforcement_failed"),
            ('{"beats": [{"ti', "refusal"),
        ],
        ids=["cut_off", "invalid", "refused_partway"],
    )
    def test_should_report_the_stop_reason_of_an_outline_whose_text_is_not_json(
        self, text: str, stop_reason: str
    ) -> None:
        server = _RecordingServer(_message_reply([_text(text)], stop_reason=stop_reason))

        with pytest.raises(GenerationError) as raised:
            _adapter(server).generate_outline(_SPEC)

        assert raised.value.stop_reason == stop_reason

    def test_should_fail_the_outline_when_it_stops_at_max_tokens_even_if_its_json_is_complete(self) -> None:
        server = _RecordingServer(_outline_reply(stop_reason="max_tokens"))

        with pytest.raises(GenerationError, match="the outline stopped at the max_tokens limit"):
            _adapter(server).generate_outline(_SPEC)

    def test_should_return_no_text_from_a_chapter_that_was_cut_off(self) -> None:
        server = _RecordingServer(_message_reply([_text("Cut off mid")], stop_reason="max_tokens"))
        adapter = _adapter(server)

        with pytest.raises(GenerationError) as raised:
            _write_prose(adapter, _brief())

        assert "Cut off mid" not in str(raised.value)


class TestTokenCounting:
    def test_should_count_cache_writes_and_reads_when_the_reply_reports_them(self) -> None:
        usage = _usage(input_tokens=10, output_tokens=50, cache_creation_input_tokens=30, cache_read_input_tokens=40)
        server = _RecordingServer(_message_reply(usage=usage))
        adapter = _adapter(server)

        _write_prose(adapter, _brief())

        assert adapter.consumed_tokens() == TokenUsage(10, 50, 30, 40)

    def test_should_count_no_cache_tokens_when_the_reply_omits_them(self) -> None:
        usage = _usage(
            input_tokens=10, output_tokens=50, cache_creation_input_tokens=None, cache_read_input_tokens=None
        )
        server = _RecordingServer(_message_reply(usage=usage))
        adapter = _adapter(server)

        _write_prose(adapter, _brief())

        assert adapter.consumed_tokens() == TokenUsage(10, 50, 0, 0)

    def test_should_count_a_chapter_that_failed_its_stop_reason(self) -> None:
        usage = _usage(input_tokens=10, output_tokens=50, cache_creation_input_tokens=7, cache_read_input_tokens=11)
        server = _RecordingServer(_message_reply(stop_reason="max_tokens", usage=usage))
        adapter = _adapter(server)

        with pytest.raises(GenerationError):
            _write_prose(adapter, _brief())

        assert adapter.consumed_tokens() == TokenUsage(10, 50, 7, 11)

    def test_should_count_an_outline_whose_text_is_not_json(self) -> None:
        usage = _usage(input_tokens=5, output_tokens=20)
        server = _RecordingServer(_message_reply([_text("not json")], usage=usage))
        adapter = _adapter(server)

        with pytest.raises(GenerationError):
            adapter.generate_outline(_SPEC)

        assert adapter.consumed_tokens() == TokenUsage(5, 20)


class TestStreamedOutline:
    def test_should_stream_the_outline(self) -> None:
        server = _RecordingServer(_outline_reply())

        _adapter(server).generate_outline(_SPEC)

        assert server.requests[0]["stream"] is True

    def test_should_request_an_outline_above_the_limit_a_non_streamed_call_allows(self) -> None:
        server = _RecordingServer(_outline_reply())

        outline = _adapter(server, GenerationConfig(model=_FIXTURE_MODEL, outline_max_tokens=21334)).generate_outline(
            _SPEC
        )

        assert (server.requests[0]["max_tokens"], len(outline)) == (21334, 1)

    def test_should_read_the_outline_from_the_last_text_block(self) -> None:
        blocks = [_thinking(), _text("Let me plan."), _text(json.dumps({"beats": [_beat("Harbour")]}))]
        server = _RecordingServer(_message_reply(blocks))

        outline = _adapter(server).generate_outline(_SPEC)

        assert outline[0].title == "Harbour"

    def test_should_fail_when_the_outline_text_is_not_json(self) -> None:
        server = _RecordingServer(_message_reply([_text("not json")]))

        with pytest.raises(GenerationError) as raised:
            _adapter(server).generate_outline(_SPEC)

        assert str(raised.value) == (
            f"the outline did not match the schema (1 error; first at the top level) (request {_REQUEST_ID})"
        )

    def test_should_fail_when_the_outline_misses_required_fields(self) -> None:
        server = _RecordingServer(_message_reply([_text(json.dumps({"beats": [{"index": 0}]}))]))

        with pytest.raises(GenerationError) as raised:
            _adapter(server).generate_outline(_SPEC)

        assert str(raised.value) == (
            f"the outline did not match the schema (2 errors; first at beats.0.title) (request {_REQUEST_ID})"
        )


class TestMissingText:
    @pytest.mark.parametrize("blocks", [[_thinking()], [_text("  \n")]], ids=["thinking_only", "blank"])
    def test_should_fail_a_chapter_without_text(self, blocks: List[Block]) -> None:
        server = _RecordingServer(_message_reply(blocks))

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert str(raised.value) == f"chapter 1 contained no text (request {_REQUEST_ID})"

    def test_should_fail_an_outline_without_text(self) -> None:
        server = _RecordingServer(_message_reply([_thinking()]))

        with pytest.raises(GenerationError) as raised:
            _adapter(server).generate_outline(_SPEC)

        assert str(raised.value) == f"the outline contained no text (request {_REQUEST_ID})"


class TestErrorReasons:
    def test_should_name_the_status_when_the_error_body_is_html(self) -> None:
        server = _RecordingServer(_html_reply(502))

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert str(raised.value) == f"chapter 1 failed: HTTP 502 (request {_REQUEST_ID})"

    def test_should_give_the_api_error_type_and_message_when_the_error_body_is_json(self) -> None:
        message = "effort: 'max' is not supported\nby this model"
        server = _RecordingServer(_status_reply(400, "invalid_request_error", message))

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert str(raised.value) == (
            "chapter 1 failed: HTTP 400 invalid_request_error: effort: 'max' is not supported by this model "
            f"(request {_REQUEST_ID})"
        )

    def test_should_cut_a_long_api_message_to_two_hundred_characters(self) -> None:
        server = _RecordingServer(_status_reply(400, "invalid_request_error", "x" * 2000))

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert (
            str(raised.value)
            == f"chapter 1 failed: HTTP 400 invalid_request_error: {'x' * 200} (request {_REQUEST_ID})"
        )

    def test_should_say_mid_stream_when_the_stream_reports_an_error_event(self) -> None:
        server = _RecordingServer(_stream_error_reply("overloaded_error", "Overloaded"))

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert str(raised.value) == f"chapter 1 failed mid-stream: overloaded_error: Overloaded (request {_REQUEST_ID})"

    @pytest.mark.parametrize(
        ("error_type", "message", "reason"),
        [
            ("invalid_request_error", {"detail": "x"}, "HTTP 400 invalid_request_error"),
            ("invalid_request_error", 7, "HTTP 400 invalid_request_error"),
            (7, "Bad effort.", "HTTP 400 Bad effort."),
            (["a"], ["b"], "HTTP 400"),
        ],
        ids=["message_object", "message_number", "type_number", "both_lists"],
    )
    def test_should_leave_out_an_error_field_that_is_not_text(self, error_type: Any, message: Any, reason: str) -> None:
        server = _RecordingServer(_status_reply(400, error_type, message))

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert str(raised.value) == f"chapter 1 failed: {reason} (request {_REQUEST_ID})"

    def test_should_leave_out_an_error_field_that_is_not_text_when_the_stream_reports_an_error_event(self) -> None:
        server = _RecordingServer(_stream_error_reply("overloaded_error", {"detail": "x"}))

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert str(raised.value) == f"chapter 1 failed mid-stream: overloaded_error (request {_REQUEST_ID})"

    def test_should_name_the_error_class_when_the_connection_drops_mid_stream(self) -> None:
        server = _RecordingServer(_dropped_stream_reply)

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert str(raised.value) == f"chapter 1 failed: APIConnectionError (request {_REQUEST_ID})"

    def test_should_name_the_error_class_when_the_connection_is_refused(self) -> None:
        server = _RecordingServer(_refused_connection_reply)

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert str(raised.value) == "chapter 1 failed: APIConnectionError"

    @pytest.mark.parametrize(
        "reply",
        [_html_reply(502), _status_reply(400, "invalid_request_error", "line one\nline two")],
        ids=["html", "json_with_newline"],
    )
    def test_should_give_a_one_line_reason_for_an_error_status(self, reply: Reply) -> None:
        server = _RecordingServer(reply)

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert "\n" not in str(raised.value)

    def test_should_give_a_one_line_reason_for_a_schema_failure(self) -> None:
        server = _RecordingServer(_message_reply([_text(json.dumps({"beats": [{"index": 0}]}))]))

        with pytest.raises(GenerationError) as raised:
            _adapter(server).generate_outline(_SPEC)

        assert "\n" not in str(raised.value)


class TestRequestIds:
    def test_should_carry_the_request_id_of_an_error_status(self) -> None:
        server = _RecordingServer(_status_reply(429, "rate_limit_error"))

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert raised.value.request_id == _REQUEST_ID

    def test_should_carry_the_request_id_of_a_failed_stop_reason(self) -> None:
        server = _RecordingServer(_message_reply(stop_reason="max_tokens"))

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert raised.value.request_id == _REQUEST_ID

    def test_should_carry_the_request_id_of_a_stream_that_dropped(self) -> None:
        server = _RecordingServer(_dropped_stream_reply)

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert raised.value.request_id == _REQUEST_ID

    def test_should_carry_no_request_id_when_the_connection_is_refused(self) -> None:
        server = _RecordingServer(_refused_connection_reply)

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter(server), _brief())

        assert raised.value.request_id is None


_CREDENTIAL_ERRORS: Dict[str, Callable[[], anthropic.AnthropicError]] = {
    "credentials": lambda: anthropic.CredentialsError("Config file not found at /fixture/config.json."),
    "workload_identity": lambda: anthropic.WorkloadIdentityError(
        "token exchange refused", status_code=401, request_id="req_token_endpoint"
    ),
}


class TestCredentialErrorsAtRequestTime:
    @pytest.mark.parametrize("kind", _CREDENTIAL_ERRORS)
    def test_should_fail_with_the_sign_in_hint_when_the_credentials_cannot_be_used(
        self, kind: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _without_anthropic_environment(monkeypatch)
        error = _CREDENTIAL_ERRORS[kind]()
        server = _RecordingServer(_message_reply())

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter_with_credentials(server, error), _brief())

        assert str(raised.value) == (
            f"chapter 1 failed: Anthropic credentials could not be loaded: {str(error).rstrip('.')}; "
            "run `ant auth login`, or set ANTHROPIC_API_KEY"
        )

    @pytest.mark.parametrize("kind", _CREDENTIAL_ERRORS)
    def test_should_send_no_request_when_the_credentials_cannot_be_used(
        self, kind: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _without_anthropic_environment(monkeypatch)
        server = _RecordingServer(_message_reply())

        with pytest.raises(GenerationError):
            _write_prose(_adapter_with_credentials(server, _CREDENTIAL_ERRORS[kind]()), _brief())

        assert server.requests == []

    def test_should_not_use_the_token_endpoints_request_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _without_anthropic_environment(monkeypatch)
        server = _RecordingServer(_message_reply())

        with pytest.raises(GenerationError) as raised:
            _write_prose(_adapter_with_credentials(server, _CREDENTIAL_ERRORS["workload_identity"]()), _brief())

        assert raised.value.request_id is None


class TestCallLog:
    def test_should_log_one_event_per_finished_call(self, caplog: pytest.LogCaptureFixture) -> None:
        server = _RecordingServer(_outline_reply(), _message_reply())
        adapter = _adapter(server)

        with caplog.at_level(logging.INFO, logger=_MODULE):
            adapter.generate_outline(_SPEC)
            _write_prose(adapter, _brief())

        assert [vars(record)["call"] for record in _call_records(caplog)] == ["outline", "prose"]

    def test_should_log_the_facts_of_a_finished_call(self, caplog: pytest.LogCaptureFixture) -> None:
        usage = _usage(input_tokens=10, output_tokens=50, cache_creation_input_tokens=30, cache_read_input_tokens=40)
        server = _RecordingServer(_message_reply(usage=usage))

        with caplog.at_level(logging.INFO, logger=_MODULE), correlation_id_scope("fixture-correlation-id"):
            _write_prose(_adapter(server), _brief())

        fields = ("correlation_id", "call", "beat_index", "request_id", "model", "stop_reason", "input_tokens")
        fields += ("cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
        assert {name: vars(_call_records(caplog)[0])[name] for name in fields} == {
            "correlation_id": "fixture-correlation-id",
            "call": "prose",
            "beat_index": 0,
            "request_id": _REQUEST_ID,
            "model": _SERVED_MODEL,
            "stop_reason": "end_turn",
            "input_tokens": 10,
            "cache_creation_input_tokens": 30,
            "cache_read_input_tokens": 40,
            "output_tokens": 50,
        }

    def test_should_log_how_long_the_call_took(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f"{_MODULE}.time", SimpleNamespace(monotonic=iter([100.0, 102.5]).__next__))
        server = _RecordingServer(_message_reply())

        with caplog.at_level(logging.INFO, logger=_MODULE):
            _write_prose(_adapter(server), _brief())

        assert vars(_call_records(caplog)[0])["duration_seconds"] == 2.5

    @pytest.mark.parametrize(
        "reply",
        [
            _status_reply(400, "invalid_request_error", "Bad effort."),
            _message_reply(stop_reason="max_tokens"),
            _stream_error_reply("overloaded_error", "Overloaded"),
            _refused_connection_reply,
        ],
        ids=["error_status", "stop_reason", "stream_error", "refused_connection"],
    )
    def test_should_leave_logging_a_failed_call_to_the_use_case(
        self, reply: Reply, caplog: pytest.LogCaptureFixture
    ) -> None:
        server = _RecordingServer(reply)

        with caplog.at_level(logging.DEBUG, logger=_MODULE), pytest.raises(GenerationError):
            _write_prose(_adapter(server), _brief())

        assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []

    def test_should_log_a_call_that_failed_its_stop_reason(self, caplog: pytest.LogCaptureFixture) -> None:
        server = _RecordingServer(_message_reply(stop_reason="max_tokens"))

        with caplog.at_level(logging.INFO, logger=_MODULE), pytest.raises(GenerationError):
            _write_prose(_adapter(server), _brief())

        assert vars(_call_records(caplog)[0])["stop_reason"] == "max_tokens"

    def test_should_log_no_credential(self, caplog: pytest.LogCaptureFixture) -> None:
        server = _RecordingServer(_outline_reply(), _message_reply())
        adapter = _adapter(server)

        with caplog.at_level(logging.DEBUG):
            adapter.generate_outline(_SPEC)
            _write_prose(adapter, _brief())

        assert not any("test-key" in str(value) for record in caplog.records for value in vars(record).values())


class TestOutlineNumbering:
    def test_should_not_ask_the_model_to_number_the_beats(self) -> None:
        server = _RecordingServer(_outline_reply())

        _adapter(server).generate_outline(_SPEC)

        assert '"index"' not in json.dumps(server.requests[0]["output_config"]["format"])

    def test_should_number_the_beats_by_their_position_whatever_the_model_writes(self) -> None:
        beats = [{"index": 7, **_beat("Opening")}, {"index": 7, **_beat("Turn")}, {"index": -1, **_beat("Close")}]
        server = _RecordingServer(_outline_reply(beats))

        outline = _adapter(server).generate_outline(
            BookSpecification(summary="A town.", num_beats=3, words_per_beat=300)
        )

        assert [brief.index for brief in outline] == [0, 1, 2]

    def test_should_collapse_whitespace_in_a_title(self) -> None:
        server = _RecordingServer(_outline_reply([_beat("  The\nKeeper  ")]))

        outline = _adapter(server).generate_outline(_SPEC)

        assert outline[0].title == "The Keeper"

    def test_should_collapse_whitespace_in_a_synopsis(self) -> None:
        server = _RecordingServer(_outline_reply([_beat("Opening", "A calm\n\n  morning. ")]))

        outline = _adapter(server).generate_outline(_SPEC)

        assert outline[0].synopsis == "A calm morning."

    @pytest.mark.parametrize(
        ("beat", "reason"),
        [
            (_beat("\n \t"), "the outline's beat 2 has an empty title"),
            (_beat("Turn", "  \n"), "the outline's beat 2 has an empty synopsis"),
        ],
        ids=["title", "synopsis"],
    )
    def test_should_fail_a_beat_whose_text_is_only_whitespace(self, beat: Dict[str, Any], reason: str) -> None:
        server = _RecordingServer(_outline_reply([_beat(), beat]))

        with pytest.raises(GenerationError) as raised:
            _adapter(server).generate_outline(_SPEC)

        assert str(raised.value) == f"{reason} (request {_REQUEST_ID})"

    @pytest.mark.parametrize(
        ("beat", "location"),
        [(_beat("T" * 121), "beats.0.title"), (_beat("Opening", "S" * 1501), "beats.0.synopsis")],
        ids=["title", "synopsis"],
    )
    def test_should_fail_a_beat_whose_text_is_too_long(self, beat: Dict[str, Any], location: str) -> None:
        server = _RecordingServer(_outline_reply([beat]))

        with pytest.raises(GenerationError) as raised:
            _adapter(server).generate_outline(_SPEC)

        assert str(raised.value) == (
            f"the outline did not match the schema (1 error; first at {location}) (request {_REQUEST_ID})"
        )


class TestCachedChapters:
    def test_should_send_the_header_each_earlier_chapter_and_then_the_instruction(self) -> None:
        server = _RecordingServer(_message_reply(), _message_reply(), _message_reply())

        _write_three_chapters(server)

        assert [block["text"] for block in _content(server.requests[2])][:3] == [
            "PRECEDING CHAPTERS SO FAR:",
            "## Opening\nFirst prose.",
            "## Turn\nSecond prose.",
        ]

    def test_should_end_the_request_with_the_instruction_for_the_new_chapter(self) -> None:
        server = _RecordingServer(_message_reply(), _message_reply(), _message_reply())

        _write_three_chapters(server)

        assert _content(server.requests[2])[3]["text"].startswith('Write chapter 3, titled "Close".')

    def test_should_mark_only_the_last_earlier_chapter_for_the_cache(self) -> None:
        server = _RecordingServer(_message_reply(), _message_reply(), _message_reply())

        _write_three_chapters(server)

        assert [index for index, block in enumerate(_content(server.requests[2])) if "cache_control" in block] == [2]

    def test_should_mark_the_latest_earlier_chapter_as_an_ephemeral_cache_block(self) -> None:
        server = _RecordingServer(_message_reply(), _message_reply(), _message_reply())

        _write_three_chapters(server)

        assert _content(server.requests[1])[1]["cache_control"] == {"type": "ephemeral"}

    def test_should_keep_every_request_within_two_breakpoints(self) -> None:
        server = _RecordingServer(_outline_reply(), _message_reply(), _message_reply(), _message_reply())
        _adapter(server).generate_outline(_SPEC)

        _write_three_chapters(server)

        assert [json.dumps(request).count('"cache_control"') for request in server.requests] == [0, 1, 2, 2]

    def test_should_repeat_the_earlier_blocks_of_the_previous_request_apart_from_their_markers(self) -> None:
        server = _RecordingServer(_message_reply(), _message_reply(), _message_reply())

        _write_three_chapters(server)

        second, third = server.requests[1], server.requests[2]
        assert (_without_cache_control(third["system"]), _without_cache_control(_content(third)[:2])) == (
            _without_cache_control(second["system"]),
            _without_cache_control(_content(second)[:2]),
        )

    def test_should_repeat_the_first_attempt_up_to_the_instruction_when_a_chapter_is_rewritten(self) -> None:
        server = _RecordingServer(_message_reply(), _message_reply())
        adapter = _adapter(server)
        brief = BeatBrief(index=2, title="Close", synopsis="s")

        _write_prose(adapter, brief, chapters=[_OPENING, _TURN])
        _write_prose(adapter, brief, corrective_note="Stay closer to the palette.", chapters=[_OPENING, _TURN])

        assert _before_instruction(server.requests[1]) == _before_instruction(server.requests[0])
