import ast
from pathlib import Path
from typing import List

from assertpy import assert_that
from pytest_archon.rule import archrule

SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src" / "colors_of_meaning"
CORRELATION_ID_MODULE = SOURCE_ROOT / "shared" / "correlation_id.py"
CLI_ROOT = SOURCE_ROOT / "interface" / "cli"
CLI_ENTRY_POINT_COUNT = 23


def test_should_maintain_domain_layer_independence():
    (
        archrule(
            "Domain Layer Independence",
            comment="Domain layer should not depend on other layers (Clean Architecture)",
        )
        .match("colors_of_meaning.domain.*")
        .should_not_import(
            "colors_of_meaning.infrastructure.*",
            "colors_of_meaning.interface.*",
            "colors_of_meaning.application.*",
        )
        .check("colors_of_meaning")
    )


def test_should_maintain_application_interface_independence():
    (
        archrule(
            "Application Interface",
            comment="Application layer should not depend on interface layer",
        )
        .match("colors_of_meaning.application.*")
        .should_not_import("colors_of_meaning.interface.*")
        .check("colors_of_meaning")
    )


def test_should_maintain_application_infrastructure_independence():
    (
        archrule(
            "Application Infrastructure",
            comment="Application layer should not depend on infrastructure layer",
        )
        .match("colors_of_meaning.application.*")
        .should_not_import("colors_of_meaning.infrastructure.*")
        .check("colors_of_meaning")
    )


def test_should_use_application_use_case_in_controller():
    (
        archrule(
            "Controller Use Case",
            comment="Interface controller should depend on application use cases",
        )
        .match("colors_of_meaning.interface.api.controller.*")
        .should_import("colors_of_meaning.application.use_case.*")
        .check("colors_of_meaning")
    )


def test_should_not_use_domain_model_in_data_transfer_object():
    (
        archrule(
            "Data Transfer Object Model",
            comment="Data Transfer Object should not depend directly on domain model",
        )
        .match("colors_of_meaning.interface.api.data_transfer_object.*")
        .should_not_import("colors_of_meaning.domain.model.*")
        .check("colors_of_meaning")
    )


def _does_not_import_argon2(module, direct_imports, all_imports):
    return not any(
        imported == "argon2" or imported.startswith("argon2.") for imported in all_imports.get(module, set())
    )


def test_should_not_ship_password_hashing_in_any_layer():
    (
        archrule(
            "No Password Hashing",
            comment="The package ships no authentication, so no module may import Argon2",
        )
        .match("colors_of_meaning.*")
        .should(_does_not_import_argon2, "does_not_import_argon2")
        .check("colors_of_meaning")
    )


def test_should_not_have_circular_dependencies():
    (
        archrule(
            "No Circular Dependencies",
            comment="No modules should have circular dependencies",
        )
        .match("colors_of_meaning.*")
        .should(
            lambda module, direct_imports, all_imports: (
                module not in direct_imports and module not in all_imports.get(module, set())
            ),
            "no_circular_dependencies",
        )
        .check("colors_of_meaning")
    )


def _does_not_import_framework(module, direct_imports, all_imports):
    frameworks = ("fastapi", "torch", "tyro", "yaml", "ot")
    return not any(
        imported == framework or imported.startswith(f"{framework}.")
        for imported in all_imports.get(module, set())
        for framework in frameworks
    )


def test_should_keep_grounding_report_free_of_frameworks():
    (
        archrule(
            "Grounding Report Purity",
            comment="The grounding report value object must not import ML, web or serialisation frameworks",
        )
        .match("colors_of_meaning.domain.model.grounding_report")
        .should(_does_not_import_framework, "does_not_import_framework")
        .check("colors_of_meaning")
    )


def test_should_keep_evaluate_grounding_use_case_off_infrastructure_and_interface():
    (
        archrule(
            "Evaluate Grounding Use Case Boundaries",
            comment="The grounding use case depends only on domain abstractions, never on infrastructure or interface",
        )
        .match("colors_of_meaning.application.use_case.evaluate_grounding_use_case")
        .should_not_import("colors_of_meaning.infrastructure.*", "colors_of_meaning.interface.*")
        .check("colors_of_meaning")
    )


def test_should_maintain_shared_module_independence():
    (
        archrule(
            "Shared Module Dependencies",
            comment="Shared module should not depend on application, infrastructure or interface",
        )
        .match("colors_of_meaning.shared.*")
        .should_not_import(
            "colors_of_meaning.application.*", "colors_of_meaning.infrastructure.*", "colors_of_meaning.interface.*"
        )
        .check("colors_of_meaning")
    )


def _called_name(function: ast.expr) -> str:
    if isinstance(function, ast.Attribute):
        return function.attr
    return function.id if isinstance(function, ast.Name) else ""


def _is_call_to(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Call) and _called_name(node.func) == name


def _parsed(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _imports_uuid4(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.ImportFrom)
        and node.module == "uuid"
        and any(alias.name == "uuid4" for alias in node.names)
    )


def _mints_uuids(path: Path) -> bool:
    return any(_imports_uuid4(node) or _is_call_to(node, "uuid4") for node in ast.walk(_parsed(path)))


def _uuid_minters() -> List[str]:
    candidates = [path for path in sorted(SOURCE_ROOT.rglob("*.py")) if path != CORRELATION_ID_MODULE]
    return [str(path.relative_to(SOURCE_ROOT)) for path in candidates if _mints_uuids(path)]


def _is_main_guard(node: ast.stmt) -> bool:
    return isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"


def _main_guards(path: Path) -> List[ast.stmt]:
    return [node for node in _parsed(path).body if _is_main_guard(node)]


def _calls_run_cli(guard: ast.stmt) -> bool:
    return any(_is_call_to(node, "run_cli") for node in ast.walk(guard))


def _cli_main_guards() -> List[ast.stmt]:
    return [guard for path in sorted(CLI_ROOT.glob("*.py")) for guard in _main_guards(path)]


def test_should_mint_uuids_only_in_the_shared_correlation_module_when_scanning_source():
    assert_that(_uuid_minters()).is_empty()


def test_should_start_every_cli_through_run_cli_when_run_as_module():
    assert_that([guard for guard in _cli_main_guards() if not _calls_run_cli(guard)]).is_empty()


def test_should_find_every_cli_entry_point_when_scanning_cli_modules():
    assert_that(_cli_main_guards()).is_length(CLI_ENTRY_POINT_COUNT)


ANTHROPIC_ADAPTER_MODULE = SOURCE_ROOT / "infrastructure" / "generation" / "anthropic_text_generator_adapter.py"


def _cast_call_lines(path: Path) -> List[int]:
    return [node.lineno for node in ast.walk(_parsed(path)) if _is_call_to(node, "cast")]


def test_should_build_sdk_requests_without_cast_when_reading_the_anthropic_adapter():
    assert_that(_cast_call_lines(ANTHROPIC_ADAPTER_MODULE)).is_empty()
