import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest.mock import MagicMock, patch

import anthropic
import httpx2
import pytest

from colors_of_meaning.domain.model.book_specification import (
    BeatBrief,
    BookSpecification,
    ToneTarget,
)
from colors_of_meaning.domain.service.text_generator import GenerationError
from colors_of_meaning.infrastructure.generation.anthropic_text_generator_adapter import (
    AnthropicTextGeneratorAdapter,
    _OutlineSchema,
)
from colors_of_meaning.shared.synesthetic_config import GenerationConfig

_MODULE = "colors_of_meaning.infrastructure.generation.anthropic_text_generator_adapter"
_FIXTURE_MODEL = "claude-fixture-model"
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


def _beat(index: int, title: str = "Opening", synopsis: str = "A calm morning.") -> Dict[str, Any]:
    return {"index": index, "title": title, "synopsis": synopsis}


def _message_body(blocks: Sequence[Block], stop_reason: Optional[str], usage: Dict[str, Optional[int]]) -> Block:
    return {
        "id": "msg_fixture",
        "type": "message",
        "role": "assistant",
        "model": _FIXTURE_MODEL,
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
    beats: Sequence[Dict[str, Any]] = (_beat(0),),
    stop_reason: Optional[str] = "end_turn",
    usage: Optional[Dict[str, Optional[int]]] = None,
) -> Reply:
    return _message_reply([_text(json.dumps({"beats": list(beats)}))], stop_reason, usage)


def _status_reply(status: int, error_type: str = "api_error", message: str = "Something failed.") -> Reply:
    def reply(request: httpx2.Request) -> httpx2.Response:
        body = {"type": "error", "error": {"type": error_type, "message": message}}
        return httpx2.Response(status, headers={"request-id": _REQUEST_ID}, json=body)

    return reply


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


def _brief(target_tone: Optional[ToneTarget] = None) -> BeatBrief:
    return BeatBrief(index=0, title="Opening", synopsis="A calm morning.", target_tone=target_tone)


def _write_prose(
    adapter: AnthropicTextGeneratorAdapter, brief: BeatBrief, corrective_note: Optional[str] = None
) -> str:
    return adapter.generate_beat_prose(brief, preceding_context="", corrective_note=corrective_note)


def _user_text(request: Dict[str, Any]) -> str:
    content: str = request["messages"][0]["content"]
    return content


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

    def test_should_prompt_cache_the_premise_system_block(self) -> None:
        server = _RecordingServer(_outline_reply())

        _adapter(server).generate_outline(_SPEC)

        assert server.requests[0]["system"][0]["cache_control"] == {"type": "ephemeral"}

    def test_should_return_beat_briefs_from_the_structured_output(self) -> None:
        server = _RecordingServer(_outline_reply([_beat(0, "Opening", "A calm morning.")]))

        outline = _adapter(server).generate_outline(_SPEC)

        assert outline[0].title == "Opening"

    def test_should_attach_tone_targets_to_the_briefs(self) -> None:
        server = _RecordingServer(_outline_reply([_beat(0), _beat(1, "Turn")]))

        outline = _adapter(server).generate_outline(_TONED_SPEC)

        assert outline[0].target_tone == ToneTarget(lightness=20.0)

    def test_should_attach_the_tone_target_of_its_position_to_a_later_brief(self) -> None:
        server = _RecordingServer(_outline_reply([_beat(0), _beat(1, "Turn")]))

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
        server = _RecordingServer(_outline_reply([_beat(0, "Opening", "A calm morning.")]), _message_reply())
        adapter = _adapter(server)
        adapter.generate_outline(_SPEC)

        _write_prose(adapter, _brief())

        assert "\n1. Opening: A calm morning." in _system_text(server.requests[1])

    def test_should_ask_for_chapter_one_when_writing_the_first_beat(self) -> None:
        server = _RecordingServer(_message_reply())

        _write_prose(_adapter(server), _brief())

        assert 'Write chapter 1, titled "Opening".' in _user_text(server.requests[0])

    def test_should_include_the_corrective_note_in_the_prompt(self) -> None:
        server = _RecordingServer(_message_reply())

        _write_prose(_adapter(server), _brief(), corrective_note="stay sombre")

        assert "stay sombre" in _user_text(server.requests[0])

    def test_should_include_preceding_context_in_the_prompt(self) -> None:
        server = _RecordingServer(_message_reply())

        _adapter(server).generate_beat_prose(_brief(), preceding_context="Earlier chapters.")

        assert "PRECEDING CHAPTERS SO FAR:\nEarlier chapters." in _user_text(server.requests[0])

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

        with pytest.raises(GenerationError):
            _adapter(server).generate_outline(_SPEC)

    @pytest.mark.parametrize("status", [429, 500, 529])
    def test_should_map_an_error_status_to_generation_error_when_prose_is_requested(self, status: int) -> None:
        server = _RecordingServer(_status_reply(status))

        with pytest.raises(GenerationError):
            _write_prose(_adapter(server), _brief())

    def test_should_map_a_refused_connection_to_generation_error(self) -> None:
        server = _RecordingServer(_refused_connection_reply)

        with pytest.raises(GenerationError):
            _write_prose(_adapter(server), _brief())


class TestClientConstruction:
    @patch(f"{_MODULE}.anthropic.Anthropic")
    def test_should_build_the_client_from_environment_when_none_is_injected(self, mock_anthropic: MagicMock) -> None:
        adapter = AnthropicTextGeneratorAdapter(GenerationConfig())

        assert adapter._client is mock_anthropic.return_value
