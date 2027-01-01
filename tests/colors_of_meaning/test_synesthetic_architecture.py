from pytest_archon.rule import archrule


def test_should_keep_the_outline_parser_free_of_upper_layers() -> None:
    (
        archrule(
            "Outline Parser Independence",
            comment="The shared outline parser must not import application, infrastructure, or interface",
        )
        .match("colors_of_meaning.shared.outline_parser")
        .should_not_import(
            "colors_of_meaning.application.*",
            "colors_of_meaning.infrastructure.*",
            "colors_of_meaning.interface.*",
        )
        .check("colors_of_meaning")
    )


def test_should_keep_pillow_out_of_domain_data_modules() -> None:
    (
        archrule(
            "Domain Data Module Imaging Isolation",
            comment="The lossless codec port and payload framing must stay free of the Pillow imaging dependency",
        )
        .match(
            "colors_of_meaning.domain.service.data_payload",
            "colors_of_meaning.domain.service.data_image_codec",
        )
        .should(
            lambda module, direct_imports, all_imports: (
                not any(imported == "PIL" or imported.startswith("PIL.") for imported in direct_imports)
            ),
            "no_pillow_import",
        )
        .check("colors_of_meaning")
    )


def test_should_keep_the_lossless_codec_model_free() -> None:
    (
        archrule(
            "Lossless Codec Model-Free",
            comment="The lossless codec must not depend on the projector, embeddings, or the semantic Lab codebook",
        )
        .match(
            "colors_of_meaning.infrastructure.visualization.pillow_data_image_codec",
            "colors_of_meaning.domain.service.data_image_codec",
            "colors_of_meaning.domain.service.data_payload",
        )
        .should_not_import(
            "colors_of_meaning.infrastructure.ml.*",
            "colors_of_meaning.infrastructure.embedding.*",
            "colors_of_meaning.infrastructure.persistence.*",
            "colors_of_meaning.domain.model.color_codebook",
        )
        .check("colors_of_meaning")
    )


def test_should_implement_dataset_repository_in_document_corpus_adapter() -> None:
    from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
    from colors_of_meaning.infrastructure.dataset.document_corpus_dataset_adapter import (
        DocumentCorpusDatasetAdapter,
    )

    assert issubclass(DocumentCorpusDatasetAdapter, DatasetRepository)


def test_should_keep_dataset_infrastructure_independent_of_the_application_layer() -> None:
    (
        archrule(
            "Dataset Infrastructure Independence",
            comment="Infrastructure dataset adapters and the seeded sampler must not import application",
        )
        .match("colors_of_meaning.infrastructure.dataset.*")
        .should_not_import("colors_of_meaning.application.*")
        .check("colors_of_meaning")
    )


def test_should_keep_structure_metric_numerical_dependencies_out_of_domain() -> None:
    (
        archrule(
            "Structure Metric Dependency Isolation",
            comment="The scipy-backed structure-preservation metric must stay out of the domain layer",
        )
        .match("colors_of_meaning.domain.*")
        .should_not_import(
            "scipy",
            "scipy.*",
            "torch",
            "torch.*",
        )
        .check("colors_of_meaning")
    )


def test_should_not_import_sklearn_in_domain_layer() -> None:
    (
        archrule(
            "Domain k-means Isolation",
            comment="The learned-codebook k-means dependency must stay out of the domain layer",
        )
        .match("colors_of_meaning.domain.*")
        .should_not_import(
            "sklearn",
            "sklearn.*",
        )
        .check("colors_of_meaning")
    )


def test_should_keep_hnswlib_out_of_domain_layer() -> None:
    (
        archrule(
            "Domain Retrieval Index Isolation",
            comment="The hnswlib nearest-neighbour index dependency must stay out of the domain layer",
        )
        .match("colors_of_meaning.domain.*")
        .should_not_import(
            "hnswlib",
            "hnswlib.*",
        )
        .check("colors_of_meaning")
    )


def test_should_rank_colour_histograms_without_an_approximate_index() -> None:
    (
        archrule(
            "Exact Colour Histogram Ranking",
            comment="Colour histograms are ranked exactly by their distance, never through an hnswlib index",
        )
        .match("colors_of_meaning.infrastructure.evaluation.color_histogram_retrieval_core")
        .match("colors_of_meaning.infrastructure.evaluation.color_histogram_classifier")
        .match("colors_of_meaning.infrastructure.evaluation.color_histogram_retriever")
        .should_not_import(
            "hnswlib",
            "hnswlib.*",
        )
        .check("colors_of_meaning")
    )


def test_should_implement_retriever_in_color_histogram_retriever() -> None:
    from colors_of_meaning.domain.service.retriever import Retriever
    from colors_of_meaning.infrastructure.evaluation.color_histogram_retriever import (
        ColorHistogramRetriever,
    )

    assert issubclass(ColorHistogramRetriever, Retriever)


def test_should_implement_retriever_in_embedding_retriever() -> None:
    from colors_of_meaning.domain.service.retriever import Retriever
    from colors_of_meaning.infrastructure.evaluation.embedding_retriever import (
        EmbeddingRetriever,
    )

    assert issubclass(EmbeddingRetriever, Retriever)


def test_should_implement_retriever_when_defining_the_document_color_retriever() -> None:
    from colors_of_meaning.domain.service.retriever import Retriever
    from colors_of_meaning.infrastructure.evaluation.document_color_retriever import (
        DocumentColorRetriever,
    )

    assert issubclass(DocumentColorRetriever, Retriever)


def test_should_implement_classifier_when_defining_the_document_color_classifier() -> None:
    from colors_of_meaning.domain.service.classifier import Classifier
    from colors_of_meaning.infrastructure.evaluation.document_color_classifier import (
        DocumentColorClassifier,
    )

    assert issubclass(DocumentColorClassifier, Classifier)


CHANCE_FLOOR_STANDARD_LIBRARY = {"collections", "dataclasses", "fractions", "math", "typing"}


def test_should_import_only_the_standard_library_when_building_the_chance_floor() -> None:
    (
        archrule(
            "Chance Floor Purity",
            comment="The chance floor is exact arithmetic over labels and needs nothing beyond the standard library",
        )
        .match("colors_of_meaning.domain.model.chance_floor")
        .should(
            lambda module, direct_imports, all_imports: set(direct_imports) <= CHANCE_FLOOR_STANDARD_LIBRARY,
            "imports_only_the_standard_library",
        )
        .check("colors_of_meaning")
    )


def test_should_confine_structure_preservation_evaluator_scipy_to_infrastructure() -> None:
    (
        archrule(
            "Structure Preservation Evaluator Infrastructure",
            comment="The Spearman evaluator implementation lives in infrastructure and may depend on scipy",
        )
        .match("colors_of_meaning.infrastructure.evaluation.structure_preservation_evaluator")
        .should_import("scipy.stats")
        .check("colors_of_meaning")
    )


def test_should_confine_cosine_histogram_calculator_scipy_to_infrastructure() -> None:
    (
        archrule(
            "Cosine Histogram Calculator Infrastructure",
            comment="The scipy-backed cosine histogram distance calculator lives in infrastructure and may depend on scipy",
        )
        .match("colors_of_meaning.infrastructure.ml.cosine_histogram_distance_calculator")
        .should_import("scipy.spatial.distance")
        .check("colors_of_meaning")
    )


def test_should_keep_optimal_transport_dependency_out_of_domain() -> None:
    (
        archrule(
            "Domain Optimal Transport Isolation",
            comment="The POT optimal-transport dependency must stay out of the domain layer",
        )
        .match("colors_of_meaning.domain.*")
        .should_not_import(
            "ot",
            "ot.*",
        )
        .check("colors_of_meaning")
    )


def test_should_confine_wasserstein_optimal_transport_to_infrastructure() -> None:
    (
        archrule(
            "Wasserstein Calculator Infrastructure",
            comment="The exact Earth-Mover distance calculator lives in infrastructure and may depend on POT",
        )
        .match("colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator")
        .should_import("ot")
        .check("colors_of_meaning")
    )


def test_should_confine_interpretability_evaluator_sklearn_to_infrastructure() -> None:
    (
        archrule(
            "Interpretability Evaluator Infrastructure",
            comment="The sklearn/scipy-backed interpretability evaluator lives in infrastructure and may depend on them",
        )
        .match("colors_of_meaning.infrastructure.evaluation.sklearn_interpretability_evaluator")
        .should_import("sklearn.metrics")
        .check("colors_of_meaning")
    )


def test_should_import_sklearn_when_building_interpretability_references() -> None:
    (
        archrule(
            "Interpretability References Infrastructure",
            comment="The PCA and probe references live in infrastructure and may depend on scikit-learn",
        )
        .match("colors_of_meaning.infrastructure.evaluation.sklearn_interpretability_references")
        .should_import("sklearn.decomposition")
        .check("colors_of_meaning")
    )


def test_should_not_import_configuration_module_in_domain_layer() -> None:
    (
        archrule(
            "Domain Configuration Isolation",
            comment="Domain layer must stay free of configuration-loading concerns",
        )
        .match("colors_of_meaning.domain.*")
        .should_not_import(
            "colors_of_meaning.shared.configuration",
            "colors_of_meaning.shared.synesthetic_config",
        )
        .check("colors_of_meaning")
    )


def test_should_import_anthropic_in_the_generation_adapter() -> None:
    (
        archrule(
            "Anthropic Adapter Infrastructure",
            comment="The Claude-backed text generator lives in infrastructure and may depend on anthropic",
        )
        .match("colors_of_meaning.infrastructure.generation.anthropic_text_generator_adapter")
        .should_import("anthropic")
        .check("colors_of_meaning")
    )


def test_should_import_anthropic_only_in_the_generation_adapter() -> None:
    (
        archrule(
            "Anthropic Confinement",
            comment="Only the Claude-backed text generator may depend on the anthropic SDK",
        )
        .match("colors_of_meaning.*")
        .exclude("colors_of_meaning.infrastructure.generation.anthropic_text_generator_adapter")
        .should(
            lambda module, direct_imports, all_imports: (
                not any(imported == "anthropic" or imported.startswith("anthropic.") for imported in direct_imports)
            ),
            "no_anthropic_import",
        )
        .check("colors_of_meaning")
    )


def test_should_implement_text_generator_in_the_anthropic_adapter() -> None:
    from colors_of_meaning.domain.service.text_generator import TextGenerator
    from colors_of_meaning.infrastructure.generation.anthropic_text_generator_adapter import (
        AnthropicTextGeneratorAdapter,
    )

    assert issubclass(AnthropicTextGeneratorAdapter, TextGenerator)
