import logging
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import anthropic
import pydantic
from anthropic.types import Message, TextBlockParam, ThinkingConfigParam, Usage
from anthropic.types.message_create_params import MessageCreateParamsBase
from pydantic import BaseModel, Field

from colors_of_meaning.domain.model.book_specification import BeatBrief, BookSpecification
from colors_of_meaning.domain.model.generated_book import GeneratedChapter, TokenUsage
from colors_of_meaning.domain.service.text_generator import GenerationError, TextGenerator
from colors_of_meaning.shared.correlation_id import current_correlation_id
from colors_of_meaning.shared.synesthetic_config import GenerationConfig

logger = logging.getLogger(__name__)

_ADAPTIVE_THINKING: ThinkingConfigParam = {"type": "adaptive"}
_API_MESSAGE_LIMIT = 200
_STREAM_ERROR_STATUS = 200
_SIGN_IN_HINT = "run `ant auth login`, or set ANTHROPIC_API_KEY"
_PRECEDING_CHAPTERS_HEADER = "PRECEDING CHAPTERS SO FAR:"
_CREDENTIAL_ERRORS = (anthropic.CredentialsError, anthropic.WorkloadIdentityError)
_CREDENTIAL_HEADERS = frozenset({"authorization", "x-api-key"})


class _BeatBriefSchema(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    synopsis: str = Field(min_length=1, max_length=1500)


class _OutlineSchema(BaseModel):
    beats: List[_BeatBriefSchema]


@dataclass(frozen=True)
class _Call:
    kind: str
    description: str
    limit_field: str
    limit: int
    beat_index: Optional[int]


class AnthropicTextGeneratorAdapter(TextGenerator):
    def __init__(self, config: GenerationConfig, client: anthropic.Anthropic) -> None:
        self._config = config
        self._client = client
        self._consumed = TokenUsage(input_tokens=0, output_tokens=0)
        self._bible = ""
        self._words_per_beat = config.words_per_beat

    def generate_outline(self, specification: BookSpecification) -> List[BeatBrief]:
        call = _Call("outline", "the outline", "generation.outline_max_tokens", self._config.outline_max_tokens, None)
        message, request_id = self._stream_message(self._outline_request(specification), call)
        parsed = _parse_outline(_text_blocks(message, call, request_id)[-1], call, request_id)
        outline = [_to_brief(position, beat, specification, request_id) for position, beat in enumerate(parsed.beats)]
        self._bible = self._book_bible(specification, outline)
        self._words_per_beat = specification.words_per_beat
        return outline

    def generate_beat_prose(
        self,
        brief: BeatBrief,
        preceding_chapters: Sequence[GeneratedChapter],
        corrective_note: Optional[str] = None,
    ) -> str:
        call = _Call(
            "prose",
            f"chapter {brief.index + 1}",
            "generation.prose_max_tokens",
            self._config.prose_max_tokens,
            brief.index,
        )
        request = self._prose_request(brief, preceding_chapters, corrective_note)
        message, request_id = self._stream_message(request, call)
        return "".join(_text_blocks(message, call, request_id))

    def consumed_tokens(self) -> TokenUsage:
        return self._consumed

    def _stream_message(self, request: MessageCreateParamsBase, call: _Call) -> Tuple[Message, Optional[str]]:
        request_id: Optional[str] = None
        started = time.monotonic()
        try:
            with self._client.messages.stream(**request) as stream:
                request_id = stream.request_id
                message = stream.get_final_message()
        except anthropic.APIStatusError as error:
            raise _status_failure(call, error, request_id) from error
        except anthropic.AnthropicError as error:
            raise _sdk_failure(call, error, request_id) from error
        self._record(message, call, request_id, time.monotonic() - started)
        _require_end_turn(message, call, request_id)
        return message, request_id

    def _record(self, message: Message, call: _Call, request_id: Optional[str], duration_seconds: float) -> None:
        usage = _token_usage(message.usage)
        self._consumed = self._consumed + usage
        logger.info(
            "Anthropic call finished",
            extra={
                "correlation_id": current_correlation_id(),
                "call": call.kind,
                "beat_index": call.beat_index,
                "request_id": request_id,
                "model": message.model,
                "stop_reason": message.stop_reason,
                "input_tokens": usage.input_tokens,
                "cache_creation_input_tokens": usage.cache_creation_input_tokens,
                "cache_read_input_tokens": usage.cache_read_input_tokens,
                "output_tokens": usage.output_tokens,
                "duration_seconds": round(duration_seconds, 3),
            },
        )

    def _outline_request(self, specification: BookSpecification) -> MessageCreateParamsBase:
        return {
            "model": self._config.model,
            "max_tokens": self._config.outline_max_tokens,
            "thinking": _ADAPTIVE_THINKING,
            "output_config": {
                "effort": self._config.effort,
                "format": {"type": "json_schema", "schema": anthropic.transform_schema(_OutlineSchema)},
            },
            "system": [_text_block(self._premise_text(specification))],
            "messages": [{"role": "user", "content": self._outline_instruction(specification)}],
        }

    def _prose_request(
        self, brief: BeatBrief, preceding_chapters: Sequence[GeneratedChapter], corrective_note: Optional[str]
    ) -> MessageCreateParamsBase:
        return {
            "model": self._config.model,
            "max_tokens": self._config.prose_max_tokens,
            "thinking": _ADAPTIVE_THINKING,
            "output_config": {"effort": self._config.effort},
            "system": [_cached_text_block(self._bible)],
            "messages": [{"role": "user", "content": self._prose_blocks(brief, preceding_chapters, corrective_note)}],
        }

    def _prose_blocks(
        self, brief: BeatBrief, preceding_chapters: Sequence[GeneratedChapter], corrective_note: Optional[str]
    ) -> List[TextBlockParam]:
        instruction = _text_block(self._prose_instruction(brief, corrective_note))
        if not preceding_chapters:
            return [instruction]
        *earlier, latest = preceding_chapters
        return [
            _text_block(_PRECEDING_CHAPTERS_HEADER),
            *(_text_block(_chapter_text(chapter)) for chapter in earlier),
            _cached_text_block(_chapter_text(latest)),
            instruction,
        ]

    def _premise_text(self, specification: BookSpecification) -> str:
        tone = specification.tone or "unspecified"
        return f"BOOK PREMISE\n{specification.summary}\n\nTARGET TONE: {tone}"

    def _outline_instruction(self, specification: BookSpecification) -> str:
        return (
            f"Plan a {specification.num_beats}-beat outline for a book built from the premise above. "
            f"Each beat becomes one chapter of roughly {specification.words_per_beat} words. "
            "Return the beats in reading order; give every beat a title and a one-paragraph synopsis."
        )

    def _book_bible(self, specification: BookSpecification, outline: List[BeatBrief]) -> str:
        lines = [self._premise_text(specification), "", "OUTLINE"]
        lines.extend(f"{brief.index + 1}. {brief.title}: {brief.synopsis}" for brief in outline)
        return "\n".join(lines)

    def _prose_instruction(self, brief: BeatBrief, corrective_note: Optional[str]) -> str:
        sections = [
            f'Write chapter {brief.index + 1}, titled "{brief.title}".',
            f"Beat synopsis: {brief.synopsis}",
            f"Write approximately {self._words_per_beat} words of polished prose that continues the book.",
        ]
        if brief.target_tone is not None:
            tone = brief.target_tone
            sections.append(
                f"Aim for this tone signature — lightness {tone.lightness}, chroma {tone.chroma}, hue {tone.hue}."
            )
        if corrective_note:
            sections.append(corrective_note)
        return "\n\n".join(sections)


def _single_line(text: str) -> str:
    return " ".join(text.split())


def _required_text(text: str, field_name: str, position: int, request_id: Optional[str]) -> str:
    normalised = _single_line(text)
    if not normalised:
        reason = f"the outline's beat {position + 1} has an empty {field_name}"
        raise GenerationError(_with_request_id(reason, request_id), request_id=request_id)
    return normalised


def _to_brief(
    position: int, beat: _BeatBriefSchema, specification: BookSpecification, request_id: Optional[str]
) -> BeatBrief:
    return BeatBrief(
        index=position,
        title=_required_text(beat.title, "title", position, request_id),
        synopsis=_required_text(beat.synopsis, "synopsis", position, request_id),
        target_tone=specification.tone_target_for(position),
    )


def _token_usage(usage: Usage) -> TokenUsage:
    return TokenUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
        cache_read_input_tokens=usage.cache_read_input_tokens or 0,
    )


def _with_request_id(reason: str, request_id: Optional[str]) -> str:
    if request_id is None:
        return reason
    return f"{reason} (request {request_id})"


def _stopped_at_limit(call: _Call, stop_reason: Optional[str]) -> str:
    return (
        f"{call.description} stopped at the max_tokens limit ({call.limit_field} = {call.limit}); "
        "raise it in the config"
    )


def _refused(call: _Call, stop_reason: Optional[str]) -> str:
    return f"{call.description} was refused by the model's safety classifier"


def _ended_without_stop_reason(call: _Call, stop_reason: Optional[str]) -> str:
    return f"{call.description}'s response ended without a stop reason"


def _stopped_otherwise(call: _Call, stop_reason: Optional[str]) -> str:
    return f"{call.description} stopped with stop reason {stop_reason}"


_STOP_REASON_FAILURES: Dict[Optional[str], Callable[[_Call, Optional[str]], str]] = {
    "max_tokens": _stopped_at_limit,
    "refusal": _refused,
    None: _ended_without_stop_reason,
}


def _require_end_turn(message: Message, call: _Call, request_id: Optional[str]) -> None:
    if message.stop_reason != "end_turn":
        describe = _STOP_REASON_FAILURES.get(message.stop_reason, _stopped_otherwise)
        raise GenerationError(
            _with_request_id(describe(call, message.stop_reason), request_id),
            stop_reason=message.stop_reason,
            request_id=request_id,
        )


def _text_blocks(message: Message, call: _Call, request_id: Optional[str]) -> List[str]:
    texts = [block.text for block in message.content if block.type == "text"]
    if not "".join(texts).strip():
        raise GenerationError(
            _with_request_id(f"{call.description} contained no text", request_id), request_id=request_id
        )
    return texts


def _counted(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _parse_outline(text: str, call: _Call, request_id: Optional[str]) -> _OutlineSchema:
    try:
        return _OutlineSchema.model_validate_json(text)
    except pydantic.ValidationError as error:
        location = ".".join(str(part) for part in error.errors()[0]["loc"]) or "the top level"
        reason = (
            f"{call.description} did not match the schema "
            f"({_counted(error.error_count(), 'error')}; first at {location})"
        )
        raise GenerationError(_with_request_id(reason, request_id), request_id=request_id) from error


def _api_text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _api_explanation(error: anthropic.APIStatusError) -> str:
    message = _api_text(error.api_message)[:_API_MESSAGE_LIMIT]
    return ": ".join(part for part in (_api_text(error.type), message) if part)


def _joined(head: str, separator: str, explanation: str) -> str:
    return f"{head}{separator}{explanation}" if explanation else head


def _status_reason(call: _Call, error: anthropic.APIStatusError) -> str:
    explanation = _api_explanation(error)
    if error.status_code == _STREAM_ERROR_STATUS:
        return _joined(f"{call.description} failed mid-stream", ": ", explanation)
    return _joined(f"{call.description} failed: HTTP {error.status_code}", " ", explanation)


def _status_failure(call: _Call, error: anthropic.APIStatusError, stream_request_id: Optional[str]) -> GenerationError:
    request_id = error.request_id or stream_request_id
    return GenerationError(_with_request_id(_status_reason(call, error), request_id), request_id=request_id)


def _sdk_failure(call: _Call, error: anthropic.AnthropicError, request_id: Optional[str]) -> GenerationError:
    if isinstance(error, _CREDENTIAL_ERRORS):
        return GenerationError(f"{call.description} failed: {_unloadable_credentials_reason(error)}")
    reason = f"{call.description} failed: {type(error).__name__}"
    return GenerationError(_with_request_id(reason, request_id), request_id=request_id)


def _unloadable_credentials_reason(error: anthropic.AnthropicError) -> str:
    return f"Anthropic credentials could not be loaded: {str(error).rstrip('.')}; {_SIGN_IN_HINT}"


def _holds_credential(client: anthropic.Anthropic) -> bool:
    if client.credentials is not None:
        return True
    return any(name.lower() in _CREDENTIAL_HEADERS and bool(value) for name, value in client.default_headers.items())


def _credentials_unavailable(reason: str) -> GenerationError:
    logger.error(
        "Anthropic credentials unavailable",
        extra={"correlation_id": current_correlation_id(), "reason": reason},
    )
    return GenerationError(reason)


def create_anthropic_text_generator(config: GenerationConfig) -> AnthropicTextGeneratorAdapter:
    try:
        client = anthropic.Anthropic()
    except anthropic.CredentialsError as error:
        raise _credentials_unavailable(_unloadable_credentials_reason(error)) from error
    if not _holds_credential(client):
        raise _credentials_unavailable(f"no Anthropic credentials: {_SIGN_IN_HINT}")
    return AnthropicTextGeneratorAdapter(config, client)


def _chapter_text(chapter: GeneratedChapter) -> str:
    return f"## {chapter.brief.title}\n{chapter.prose}"


def _text_block(text: str) -> TextBlockParam:
    return {"type": "text", "text": text}


def _cached_text_block(text: str) -> TextBlockParam:
    return {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}
