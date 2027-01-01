import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, List, Set

from colors_of_meaning.application.use_case.analyze_narrative_arc_use_case import (
    AnalyzeNarrativeArcUseCase,
)
from colors_of_meaning.application.use_case.generate_book_use_case import GenerateBookUseCase
from colors_of_meaning.domain.model.book_specification import BookSpecification
from colors_of_meaning.domain.model.generated_book import GeneratedBook, GeneratedChapter, GenerationFailure
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.domain.service.text_generator import GenerationError
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import (
    SentenceEmbeddingAdapter,
)
from colors_of_meaning.infrastructure.generation.anthropic_text_generator_adapter import (
    create_anthropic_text_generator,
)
from colors_of_meaning.infrastructure.ml.color_mapper_factory import load_color_mapper
from colors_of_meaning.infrastructure.ml.distance_calculator_factory import create_distance_calculator
from colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer import (
    MatplotlibFigureRenderer,
)
from colors_of_meaning.interface.cli.codebook_loading import load_codebook
from colors_of_meaning.shared.configuration import DEFAULT_CODEBOOK_NAME
from colors_of_meaning.shared.synesthetic_config import DistanceMetric, Effort, MapperType, SynestheticConfig
from colors_of_meaning.shared.correlation_id import current_correlation_id
from colors_of_meaning.interface.cli.entry_point import run_cli
from colors_of_meaning.interface.cli.flag_resolution import ConfigPath, FromConfig, filled, resolve_flags

logger = logging.getLogger(__name__)


@dataclass
class GenerateArgs:
    summary: str = ""
    summary_file: str = ""
    config: str = "configs/structured.yaml"
    model_path: str = "artifacts/models/structured_projector.pth"
    codebook_name: str = DEFAULT_CODEBOOK_NAME
    num_beats: Annotated[FromConfig[int], ConfigPath("generation.num_beats")] = None
    words_per_beat: Annotated[FromConfig[int], ConfigPath("generation.words_per_beat")] = None
    tone: str = ""
    retry_budget: Annotated[FromConfig[int], ConfigPath("generation.retry_budget")] = None
    drift_threshold: Annotated[FromConfig[float], ConfigPath("generation.drift_threshold")] = None
    model: Annotated[FromConfig[str], ConfigPath("generation.model")] = None
    effort: Annotated[FromConfig[Effort], ConfigPath("generation.effort")] = None
    mapper_type: MapperType = "structured"
    distance: Annotated[FromConfig[DistanceMetric], ConfigPath("distance.metric")] = None
    output_dir: str = "reports/book"
    figure_path: str = "reports/figures/story_book.png"


def _read_summary(args: GenerateArgs) -> str:
    if args.summary_file:
        return Path(args.summary_file).read_text(encoding="utf-8")
    if args.summary:
        return args.summary
    raise ValueError("provide --summary or --summary-file")


def _build_specification(args: GenerateArgs) -> BookSpecification:
    return BookSpecification(
        summary=_read_summary(args),
        num_beats=filled(args.num_beats),
        words_per_beat=filled(args.words_per_beat),
        tone=args.tone or None,
    )


def _build_mapper(args: GenerateArgs, config: SynestheticConfig) -> ColorMapper:
    return load_color_mapper(args.mapper_type, config, args.model_path)


def _build_narrative_arc_analyzer(args: GenerateArgs, config: SynestheticConfig) -> AnalyzeNarrativeArcUseCase:
    codebook = load_codebook(args.codebook_name)
    return AnalyzeNarrativeArcUseCase(
        embedding=SentenceEmbeddingAdapter(),
        structured_mapper=_build_mapper(args, config),
        codebook=codebook,
        distance_calculator=create_distance_calculator(config.distance.metric, codebook, config.distance),
    )


def _build_use_case(args: GenerateArgs, config: SynestheticConfig) -> GenerateBookUseCase:
    text_generator = create_anthropic_text_generator(config.generation)
    return GenerateBookUseCase(
        text_generator=text_generator,
        narrative_arc_analyzer=_build_narrative_arc_analyzer(args, config),
        drift_threshold=config.generation.drift_threshold,
        retry_budget=config.generation.retry_budget,
    )


_SLUG_LIMIT = 60
_ARC_REPORT_NAME = "arc.md"
_CHAPTER_FILE_NAME = re.compile(r"(?:0[1-9]|[1-9][0-9]+)_(?P<slug>.+)\.md")


def _slugify(title: str) -> str:
    slug = "".join(character if character.isalnum() else "_" for character in title.lower())
    return slug.strip("_")[:_SLUG_LIMIT].rstrip("_") or "chapter"


def _strip_leading_heading(prose: str) -> str:
    body = prose.lstrip()
    if not body.startswith("# "):
        return body
    _, _, remainder = body.partition("\n")
    return remainder.lstrip()


def _write_chapter(output_dir: Path, chapter: GeneratedChapter) -> None:
    filename = f"{chapter.brief.index + 1:02d}_{_slugify(chapter.brief.title)}.md"
    destination = output_dir / filename
    body = _strip_leading_heading(chapter.prose)
    destination.write_text(f"# {chapter.brief.title}\n\n{body}\n", encoding="utf-8")


def _arc_rows(book: GeneratedBook, flagged: Set[int]) -> List[str]:
    rows = []
    for chapter, point, coherence in zip(book.chapters, book.arc.points, book.arc.coherence_series, strict=True):
        marker = "yes" if chapter.brief.index in flagged else "no"
        title = chapter.brief.title.replace("|", "\\|")
        rows.append(
            f"| {chapter.brief.index + 1} | {title} | {point.lightness:.2f} | "
            f"{point.chroma:.2f} | {point.hue_degrees:.1f} | {coherence:.4f} | {marker} |"
        )
    return rows


def _failed_chapter(book: GeneratedBook, failure: GenerationFailure) -> str:
    return f"chapter {failure.beat_index + 1} of {book.specification.num_beats}"


def _status_line(book: GeneratedBook) -> str:
    failure = book.metadata.failure
    if failure is None:
        return "Status: complete"
    return f"Status: incomplete — {_failed_chapter(book, failure)} failed: {failure.reason}"


def _arc_summary_lines(args: GenerateArgs, book: GeneratedBook) -> List[str]:
    tokens = book.metadata.total_tokens
    return [
        _status_line(book),
        f"Correlation id: {current_correlation_id()}",
        f"Model: {args.model} (effort {args.effort}). "
        f"Chapters: {book.chapter_count} of {book.specification.num_beats}. "
        f"Retries: {book.metadata.total_retries}. Flagged: {len(book.metadata.flagged_beat_indices)}.",
        f"Tokens: {tokens.input_tokens} uncached input + {tokens.cache_creation_input_tokens} cache writes + "
        f"{tokens.cache_read_input_tokens} cache reads = {tokens.total_input_tokens} input / "
        f"{tokens.output_tokens} output.",
    ]


def _arc_report_lines(args: GenerateArgs, book: GeneratedBook) -> List[str]:
    flagged = set(book.metadata.flagged_beat_indices)
    return [
        "# Generated book — colour compass audit",
        "",
        "An LLM wrote each chapter; the narrative colour compass measured every beat against the",
        "emerging book palette and flagged the ones whose coherence drifted beyond the threshold.",
        "",
        *_arc_summary_lines(args, book),
        "",
        "| chapter | title | lightness | chroma | hue_deg | coherence | flagged |",
        "|---|---|---|---|---|---|---|",
        *_arc_rows(book, flagged),
        "",
    ]


def _is_chapter_file_name(name: str) -> bool:
    match = _CHAPTER_FILE_NAME.fullmatch(name)
    return match is not None and _slugify(match["slug"]) == match["slug"]


def _is_earlier_book_file(path: Path) -> bool:
    is_book_name = path.name == _ARC_REPORT_NAME or _is_chapter_file_name(path.name)
    return is_book_name and path.is_file()


def _remove_earlier_book(output_dir: Path) -> None:
    earlier = [path for path in output_dir.iterdir() if _is_earlier_book_file(path)]
    for path in earlier:
        path.unlink()
    logger.info(
        "Removed earlier book files",
        extra={"correlation_id": current_correlation_id(), "removed_files": len(earlier)},
    )


def _write_book(args: GenerateArgs, book: GeneratedBook) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _remove_earlier_book(output_dir)
    for chapter in book.chapters:
        _write_chapter(output_dir, chapter)
    (output_dir / _ARC_REPORT_NAME).write_text("\n".join(_arc_report_lines(args, book)), encoding="utf-8")
    print(f"Saved {book.chapter_count} chapters and arc.md to {args.output_dir}")


def _render_figure(book: GeneratedBook, figure_path: str) -> None:
    MatplotlibFigureRenderer().render_narrative_arc(book.arc, figure_path)
    print(f"Saved {figure_path}")


def _print_summary(book: GeneratedBook) -> None:
    print(f"\n=== Generated book: {book.chapter_count} chapters ===")
    flagged_chapters = [index + 1 for index in book.metadata.flagged_beat_indices]
    print(f"Retries: {book.metadata.total_retries}. Flagged chapters: {flagged_chapters}.")


def _stop_line(args: GenerateArgs, book: GeneratedBook, failure: GenerationFailure) -> str:
    reason = failure.reason.rstrip(".")
    chapters = "chapter" if book.chapter_count == 1 else "chapters"
    return (
        f"Book generation stopped at {_failed_chapter(book, failure)}: {reason}. "
        f"Saved {book.chapter_count} {chapters} to {args.output_dir}."
    )


def _exit_if_incomplete(args: GenerateArgs, book: GeneratedBook) -> None:
    failure = book.metadata.failure
    if failure is not None:
        raise SystemExit(_stop_line(args, book, failure))


def _failure_line(args: GenerateArgs, error: GenerationError) -> str:
    reason = str(error).rstrip(".")
    return f"Book generation failed: {reason}. Nothing was written; {args.output_dir} still holds any earlier book."


def _log_startup(args: GenerateArgs, correlation_id: str) -> None:
    logger.info(
        "Starting book generation",
        extra={
            "correlation_id": correlation_id,
            "model": args.model,
            "effort": args.effort,
            "num_beats": args.num_beats,
            "words_per_beat": args.words_per_beat,
            "retry_budget": args.retry_budget,
            "drift_threshold": args.drift_threshold,
        },
    )


def main(args: GenerateArgs) -> None:
    run = resolve_flags(args, SynestheticConfig.from_yaml(args.config))
    _generate_book(run.args, run.config)


def _generate_book(args: GenerateArgs, config: SynestheticConfig) -> None:
    correlation_id = current_correlation_id()
    specification = _build_specification(args)
    _log_startup(args, correlation_id)
    try:
        book = _build_use_case(args, config).execute(specification)
    except GenerationError as error:
        raise SystemExit(_failure_line(args, error)) from error
    _write_book(args, book)
    _render_figure(book, args.figure_path)
    _print_summary(book)
    _exit_if_incomplete(args, book)


if __name__ == "__main__":
    run_cli(main, GenerateArgs)
