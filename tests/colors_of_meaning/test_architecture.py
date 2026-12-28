import ast
import dataclasses
import importlib
import sys
from dataclasses import dataclass, field
from functools import cache
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import (
    Annotated,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
    TypeGuard,
    Union,
    get_args,
    get_type_hints,
)

import tyro
from assertpy import assert_that
from pytest_archon.collect import ImportMap, collect_imports, recurse_imports, walk
from pytest_archon.rule import ConstraintPredicate, archrule

from colors_of_meaning.interface.cli.flag_resolution import ConfigPath, FromConfig
from colors_of_meaning.interface.cli.main import COMMAND_LOADERS

PACKAGE = "colors_of_meaning"
SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src" / "colors_of_meaning"
CORRELATION_ID_MODULE = SOURCE_ROOT / "shared" / "correlation_id.py"
CLI_ROOT = SOURCE_ROOT / "interface" / "cli"
CLI_PACKAGE = "colors_of_meaning.interface.cli"
CLI_ENTRY_POINT_COUNT = 23
INNER_LAYER_TOP_LEVEL_MODULES = frozenset(sys.stdlib_module_names) | {"numpy"}
DOMAIN_REACHABLE_LAYERS = ("colors_of_meaning.domain", "colors_of_meaning.shared")
APPLICATION_REACHABLE_LAYERS = ("colors_of_meaning.application", *DOMAIN_REACHABLE_LAYERS)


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


def test_should_keep_infrastructure_independent_of_interface_when_checking_every_adapter():
    (
        archrule(
            "Infrastructure Interface Independence",
            comment="No infrastructure module, in any sub-package, may depend on the interface layer",
        )
        .match("colors_of_meaning.infrastructure", "colors_of_meaning.infrastructure.*")
        .should_not_import("colors_of_meaning.interface", "colors_of_meaning.interface.*")
        .check(PACKAGE)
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


def _parent_package(module: str, all_imports: ImportMap) -> Set[str]:
    parent = module.rpartition(".")[0]
    return {parent} if parent in all_imports else set()


def _with_parent_packages(all_imports: ImportMap) -> ImportMap:
    return {module: imports | _parent_package(module, all_imports) for module, imports in all_imports.items()}


def _reachable(module: str, all_imports: ImportMap) -> Set[str]:
    return {path[-1] for path in recurse_imports(module, _with_parent_packages(all_imports))}


def _is_within(imported: str, prefix: str) -> bool:
    return imported == prefix or imported.startswith(f"{prefix}.")


def _is_allowed_inner_layer_import(imported: str, allowed_layers: Tuple[str, ...]) -> bool:
    if _is_within(imported, PACKAGE):
        return imported == PACKAGE or any(_is_within(imported, layer) for layer in allowed_layers)
    return imported.split(".")[0] in INNER_LAYER_TOP_LEVEL_MODULES


def _only_standard_library_numpy_and(*allowed_layers: str) -> ConstraintPredicate:
    def reaches_only_allowed_modules(module: str, direct_imports: Set[str], all_imports: ImportMap) -> bool:
        return all(
            _is_allowed_inner_layer_import(imported, allowed_layers) for imported in _reachable(module, all_imports)
        )

    return reaches_only_allowed_modules


def test_should_reach_what_every_parent_package_imports_when_a_module_imports_nothing_itself():
    root_package_imports_torch = {"package": {"torch"}, "package.layer": set(), "package.layer.module": set()}

    assert_that(_reachable("package.layer.module", root_package_imports_torch)).contains("torch")


def test_should_reach_only_the_standard_library_numpy_domain_and_shared_when_importing_any_domain_module():
    (
        archrule(
            "Domain Allowlist",
            comment="Every domain module transitively reaches only the standard library, numpy, domain and shared",
        )
        .match("colors_of_meaning.domain", "colors_of_meaning.domain.*")
        .should(
            _only_standard_library_numpy_and(*DOMAIN_REACHABLE_LAYERS),
            "reaches_only_the_standard_library_numpy_domain_and_shared",
        )
        .check(PACKAGE)
    )


def test_should_reach_only_the_standard_library_numpy_and_inner_layers_when_importing_any_application_module():
    (
        archrule(
            "Application Allowlist",
            comment="Every application module transitively reaches only the standard library, numpy, "
            "application, domain and shared",
        )
        .match("colors_of_meaning.application", "colors_of_meaning.application.*")
        .should(
            _only_standard_library_numpy_and(*APPLICATION_REACHABLE_LAYERS),
            "reaches_only_the_standard_library_numpy_application_domain_and_shared",
        )
        .check(PACKAGE)
    )


def _does_not_reach_argon2(module: str, direct_imports: Set[str], all_imports: ImportMap) -> bool:
    return not any(_is_within(imported, "argon2") for imported in _reachable(module, all_imports))


def test_should_not_ship_password_hashing_in_any_layer():
    (
        archrule(
            "No Password Hashing",
            comment="The package ships no authentication, so no module may import Argon2, directly or through another",
        )
        .match(PACKAGE, "colors_of_meaning.*")
        .should(_does_not_reach_argon2, "does_not_reach_argon2")
        .check(PACKAGE)
    )


def _package_import_graph() -> Dict[str, Set[str]]:
    imports = collect_imports(PACKAGE, walk)
    return {module: {target for target in targets if target in imports} for module, targets in imports.items()}


def _import_cycle(graph: Dict[str, Set[str]]) -> List[str]:
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as error:
        return list(error.args[1])
    return []


def test_should_find_no_import_cycle_when_building_the_package_import_graph():
    assert_that(_import_cycle(_package_import_graph())).is_empty()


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


@cache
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


def _starts_through_run_cli(path: Path) -> bool:
    return any(_calls_run_cli(guard) for guard in _main_guards(path))


def _run_cli_stems(cli_root: Path) -> List[str]:
    return [path.stem for path in sorted(cli_root.glob("*.py")) if _starts_through_run_cli(path)]


def _cli_module_names() -> List[str]:
    return [f"{CLI_PACKAGE}.{stem}" for stem in _run_cli_stems(CLI_ROOT)]


def _dispatch_table_mismatches(commands: Iterable[str], cli_root: Path = CLI_ROOT) -> List[str]:
    started = set(_run_cli_stems(cli_root))
    listed = set(commands)
    undispatched = [f"not dispatched: {stem}" for stem in sorted(started - listed)]
    return undispatched + [f"not a CLI: {command}" for command in sorted(listed - started)]


def test_should_mint_uuids_only_in_the_shared_correlation_module_when_scanning_source():
    assert_that(_uuid_minters()).is_empty()


def test_should_start_every_cli_through_run_cli_when_run_as_module():
    assert_that([guard for guard in _cli_main_guards() if not _calls_run_cli(guard)]).is_empty()


def test_should_find_every_cli_entry_point_when_scanning_cli_modules():
    assert_that(_cli_main_guards()).is_length(CLI_ENTRY_POINT_COUNT)


def test_should_name_every_cli_started_through_run_cli_when_listing_cli_modules():
    assert_that(_cli_module_names()).is_length(CLI_ENTRY_POINT_COUNT)


def test_should_dispatch_exactly_the_clis_started_through_run_cli_when_reading_the_command_table():
    assert_that(_dispatch_table_mismatches(COMMAND_LOADERS)).is_empty()


def test_should_load_the_module_its_command_names_when_calling_each_dispatcher_loader():
    assert_that({command: load().__name__ for command, load in COMMAND_LOADERS.items()}).is_equal_to(
        {command: f"{CLI_PACKAGE}.{command}" for command in COMMAND_LOADERS}
    )


PLANTED_CLI_MODULE = """\
from colors_of_meaning.interface.cli.entry_point import run_cli


def main(args):
    return None


if __name__ == "__main__":
    run_cli(main, object)
"""
PLANTED_CLI_HELPER_MODULE = """\
def helper():
    return None
"""
PLANTED_CLI_TREE = {
    "planted_dispatched.py": PLANTED_CLI_MODULE,
    "planted_undispatched.py": PLANTED_CLI_MODULE,
    "planted_helper.py": PLANTED_CLI_HELPER_MODULE,
}
PLANTED_COMMAND_TABLE = ("planted_dispatched", "planted_helper", "planted_ghost")


def test_should_flag_the_planted_undispatched_cli_and_the_planted_non_clis_when_comparing_a_planted_table(
    tmp_path: Path,
):
    cli_root = _planted_tree(tmp_path / "cli", PLANTED_CLI_TREE)

    assert_that(_dispatch_table_mismatches(PLANTED_COMMAND_TABLE, cli_root)).is_equal_to(
        ["not dispatched: planted_undispatched", "not a CLI: planted_ghost", "not a CLI: planted_helper"]
    )


def test_should_use_application_use_case_in_every_cli_when_started_through_run_cli():
    (
        archrule(
            "CLI Use Case",
            comment="Every CLI started through run_cli should import an application use case itself",
        )
        .match(*_cli_module_names())
        .should_import("colors_of_meaning.application.use_case.*")
        .check(PACKAGE, only_direct_imports=True)
    )


ANTHROPIC_ADAPTER_MODULE = SOURCE_ROOT / "infrastructure" / "generation" / "anthropic_text_generator_adapter.py"


def _cast_call_lines(path: Path) -> List[int]:
    return [node.lineno for node in ast.walk(_parsed(path)) if _is_call_to(node, "cast")]


def test_should_build_sdk_requests_without_cast_when_reading_the_anthropic_adapter():
    assert_that(_cast_call_lines(ANTHROPIC_ADAPTER_MODULE)).is_empty()


TESTS_ROOT = Path(__file__).resolve().parents[1]
TEST_MODULE_PREFIX = "test_"
TEST_NAME_PREFIX = "test_should_"
CHECKS_PER_TEST_CEILING = 2
BARE_MOCK_CHECKS = frozenset({"assert_called_once", "assert_called"})
NUMPY_MODULE_NAMES = frozenset({"np", "numpy"})
NUMPY_RANDOM_MODULE = "numpy.random"
SEEDED_RNG_NAMES = frozenset(
    {
        "default_rng",
        "Generator",
        "SeedSequence",
        "BitGenerator",
        "PCG64",
        "PCG64DXSM",
        "MT19937",
        "Philox",
        "SFC64",
    }
)
GLOBAL_RNG_EXEMPT_MODULES = frozenset({Path("colors_of_meaning") / "shared" / "test_determinism.py"})
ASSERTION_STATEMENT_TYPES = (ast.Expr, ast.Assert, ast.Return, ast.Assign, ast.AnnAssign)
RAISES_CALL_STATEMENT_TYPES = (ast.Expr, ast.Assign)
CHECK_NODE_TYPES = (*ASSERTION_STATEMENT_TYPES, ast.withitem)
GLOBAL_RNG_NODE_TYPES = (ast.Attribute, ast.Import, ast.ImportFrom, ast.Call)

FunctionNode = Union[ast.FunctionDef, ast.AsyncFunctionDef]


def _is_test_function(node: ast.AST) -> TypeGuard[FunctionNode]:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")


def _is_test_class(node: ast.AST) -> TypeGuard[ast.ClassDef]:
    return isinstance(node, ast.ClassDef) and node.name.startswith("Test")


def _test_class_parts(test_class: ast.ClassDef) -> List[ast.AST]:
    return [*test_class.body, *test_class.decorator_list, *test_class.bases, *test_class.keywords]


def _split_test_classes(node: ast.stmt) -> List[ast.AST]:
    return _test_class_parts(node) if _is_test_class(node) else [node]


def _module_parts(module: ast.Module) -> List[ast.AST]:
    return [part for node in module.body for part in _split_test_classes(node)]


def _test_functions(module: ast.Module) -> List[FunctionNode]:
    return [part for part in _module_parts(module) if _is_test_function(part)]


def _is_test_module(path: Path) -> bool:
    return path.name.startswith(TEST_MODULE_PREFIX)


def _parts_outside_tests(path: Path) -> List[ast.AST]:
    module = _parsed(path)
    if not _is_test_module(path):
        return list(module.body)
    return [part for part in _module_parts(module) if not _is_test_function(part)]


def _python_modules(root: Path) -> List[Path]:
    return sorted(root.rglob("*.py"))


def _test_modules(root: Path) -> List[Path]:
    return [path for path in _python_modules(root) if _is_test_module(path)]


@cache
def _walked(node: ast.AST) -> Tuple[ast.AST, ...]:
    return tuple(ast.walk(node))


def _of_types(nodes: Tuple[ast.AST, ...], node_types: Tuple[type, ...]) -> List[ast.AST]:
    return [node for node in nodes if isinstance(node, node_types)]


def _nodes_of_types(parts: List[ast.AST], node_types: Tuple[type, ...]) -> List[ast.AST]:
    return [node for part in parts for node in _of_types(_walked(part), node_types)]


def _located(root: Path, path: Path, line: int) -> str:
    return f"{path.relative_to(root)}:{line}"


def _located_tests(root: Path) -> List[Tuple[str, FunctionNode]]:
    return [
        (_located(root, path, test.lineno), test)
        for path in _test_modules(root)
        for test in _test_functions(_parsed(path))
    ]


def _scanned_test_names(root: Path) -> List[str]:
    return [test.name for _, test in _located_tests(root)]


def _misnamed_tests(root: Path) -> List[str]:
    return [
        f"{location} {test.name}"
        for location, test in _located_tests(root)
        if not test.name.startswith(TEST_NAME_PREFIX)
    ]


def _is_assertion_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _called_name(node.func).startswith("assert_")


def _calls_an_assertion(node: ast.AST) -> bool:
    return any(_is_assertion_call(call) for call in _of_types(_walked(node), (ast.Call,)))


@cache
def _is_assertion_statement(node: ast.AST) -> bool:
    if isinstance(node, ast.Assert):
        return True
    return isinstance(node, ASSERTION_STATEMENT_TYPES) and _calls_an_assertion(node)


def _is_raises_block(node: ast.AST) -> bool:
    return isinstance(node, ast.withitem) and _is_call_to(node.context_expr, "raises")


def _is_raises_call_statement(node: ast.AST) -> bool:
    return isinstance(node, RAISES_CALL_STATEMENT_TYPES) and _is_call_to(node.value, "raises")


def _is_check(node: ast.AST) -> bool:
    return _is_assertion_statement(node) or _is_raises_block(node) or _is_raises_call_statement(node)


def _checks(test: FunctionNode) -> List[ast.AST]:
    return [node for node in _of_types(_walked(test), CHECK_NODE_TYPES) if _is_check(node)]


def _over_checked_tests(root: Path) -> List[str]:
    return [
        f"{location} {test.name}"
        for location, test in _located_tests(root)
        if len(_checks(test)) > CHECKS_PER_TEST_CEILING
    ]


def _assertions_outside_tests(root: Path, path: Path) -> List[str]:
    candidates = _nodes_of_types(_parts_outside_tests(path), ASSERTION_STATEMENT_TYPES)
    return [_located(root, path, node.lineno) for node in candidates if _is_assertion_statement(node)]


def _hidden_assertions(root: Path) -> List[str]:
    return [location for path in _python_modules(root) for location in _assertions_outside_tests(root, path)]


def _is_argumentless_call(node: ast.AST) -> TypeGuard[ast.Call]:
    return isinstance(node, ast.Call) and not node.args and not node.keywords


def _is_bare_mock_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Expr)
        and _is_argumentless_call(node.value)
        and _called_name(node.value.func) in BARE_MOCK_CHECKS
    )


def _reads_called_flag(node: ast.AST) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "called"


def _is_true_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _compares_called_flag_to_true(test: ast.expr) -> bool:
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.ops[0], (ast.Is, ast.Eq))
        and _reads_called_flag(test.left)
        and _is_true_constant(test.comparators[0])
    )


def _asserts_called_flag(node: ast.AST) -> bool:
    return isinstance(node, ast.Assert) and (_reads_called_flag(node.test) or _compares_called_flag_to_true(node.test))


def _receivers_of(node: ast.AST, method: str) -> List[ast.expr]:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == method:
        return [node.func.value]
    return []


def _is_assert_that_on_called_flag(node: ast.AST) -> bool:
    return _is_call_to(node, "assert_that") and any(_reads_called_flag(subject) for subject in node.args[:1])


def _affirms_asserted_called_flag(node: ast.AST) -> bool:
    return isinstance(node, ast.Expr) and any(
        _is_assert_that_on_called_flag(receiver) for receiver in _receivers_of(node.value, "is_true")
    )


def _is_bare_check(node: ast.AST) -> bool:
    return _is_bare_mock_call(node) or _asserts_called_flag(node) or _affirms_asserted_called_flag(node)


def _checks_only_bare_calls(test: FunctionNode) -> bool:
    checks = _checks(test)
    return bool(checks) and all(_is_bare_check(check) for check in checks)


def _bare_call_tests(root: Path) -> List[str]:
    return [f"{location} {test.name}" for location, test in _located_tests(root) if _checks_only_bare_calls(test)]


def _is_numpy_random_module(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "random"
        and isinstance(node.value, ast.Name)
        and node.value.id in NUMPY_MODULE_NAMES
    )


def _is_global_rng_attribute(node: ast.AST) -> TypeGuard[ast.Attribute]:
    return isinstance(node, ast.Attribute) and node.attr not in SEEDED_RNG_NAMES and _is_numpy_random_module(node.value)


def _global_rng_attribute_draws(node: ast.AST) -> List[Tuple[int, str]]:
    return [(node.lineno, node.attr)] if _is_global_rng_attribute(node) else []


def _is_numpy_random_import(node: ast.AST) -> TypeGuard[ast.ImportFrom]:
    return isinstance(node, ast.ImportFrom) and node.module == NUMPY_RANDOM_MODULE


def _global_rng_import_draws(node: ast.AST) -> List[Tuple[int, str]]:
    if not _is_numpy_random_import(node):
        return []
    return [(node.lineno, alias.name) for alias in node.names if alias.name not in SEEDED_RNG_NAMES]


def _binds_the_numpy_random_module(node: Union[ast.Import, ast.ImportFrom], alias: ast.alias) -> bool:
    if isinstance(node, ast.ImportFrom):
        return node.module == "numpy" and alias.name == "random"
    return alias.name == NUMPY_RANDOM_MODULE and alias.asname is not None


def _numpy_random_module_bindings(node: ast.AST) -> List[Tuple[int, str]]:
    if not isinstance(node, (ast.Import, ast.ImportFrom)):
        return []
    return [(node.lineno, NUMPY_RANDOM_MODULE) for alias in node.names if _binds_the_numpy_random_module(node, alias)]


def _names_a_seeded_generator(function: ast.expr) -> bool:
    if isinstance(function, ast.Attribute):
        return function.attr in SEEDED_RNG_NAMES and _is_numpy_random_module(function.value)
    return isinstance(function, ast.Name) and function.id in SEEDED_RNG_NAMES


def _unseeded_generator_draws(node: ast.AST) -> List[Tuple[int, str]]:
    if not _is_argumentless_call(node):
        return []
    return [(node.lineno, ast.unparse(node))] if _names_a_seeded_generator(node.func) else []


GLOBAL_RNG_DETECTORS = (
    _global_rng_attribute_draws,
    _global_rng_import_draws,
    _numpy_random_module_bindings,
    _unseeded_generator_draws,
)


def _global_rng_draws_at(node: ast.AST) -> List[Tuple[int, str]]:
    return [draw for detect in GLOBAL_RNG_DETECTORS for draw in detect(node)]


def _global_rng_draws_in(root: Path, path: Path) -> List[str]:
    return [
        f"{_located(root, path, line)} {name}"
        for node in _nodes_of_types(_module_parts(_parsed(path)), GLOBAL_RNG_NODE_TYPES)
        for line, name in _global_rng_draws_at(node)
    ]


def _is_exempt_from_the_rng_gate(root: Path, path: Path, exempt: FrozenSet[Path]) -> bool:
    return path.relative_to(root) in exempt


def _rng_scanned_modules(root: Path, exempt: FrozenSet[Path]) -> List[Path]:
    return [path for path in _python_modules(root) if not _is_exempt_from_the_rng_gate(root, path, exempt)]


def _global_rng_draws(root: Path, exempt: FrozenSet[Path] = GLOBAL_RNG_EXEMPT_MODULES) -> List[str]:
    return [draw for path in _rng_scanned_modules(root, exempt) for draw in _global_rng_draws_in(root, path)]


def _drawing_modules(draws: List[str]) -> Set[str]:
    return {draw.split(":")[0] for draw in draws}


def test_should_start_every_test_name_with_test_should_when_scanning_test_modules():
    assert_that(_misnamed_tests(TESTS_ROOT)).is_empty()


def test_should_find_the_naming_gate_itself_when_scanning_test_modules():
    assert_that(_scanned_test_names(TESTS_ROOT)).contains(
        test_should_start_every_test_name_with_test_should_when_scanning_test_modules.__name__
    )


def test_should_miss_the_naming_gate_when_scanning_an_empty_directory(tmp_path: Path):
    assert_that(_scanned_test_names(tmp_path)).does_not_contain(
        test_should_start_every_test_name_with_test_should_when_scanning_test_modules.__name__
    )


def test_should_assert_only_inside_test_functions_when_scanning_test_modules():
    assert_that(_hidden_assertions(TESTS_ROOT)).is_empty()


def test_should_keep_every_test_within_two_checks_when_counting_assertions():
    assert_that(_over_checked_tests(TESTS_ROOT)).is_empty()


def test_should_check_more_than_bare_mock_calls_when_scanning_test_functions():
    assert_that(_bare_call_tests(TESTS_ROOT)).is_empty()


def test_should_draw_only_from_seeded_generators_when_scanning_test_modules():
    assert_that(_global_rng_draws(TESTS_ROOT)).is_empty()


def test_should_find_global_draws_only_in_the_determinism_tests_when_scanning_without_the_exemption():
    assert_that(_drawing_modules(_global_rng_draws(TESTS_ROOT, frozenset()))).is_equal_to(
        {str(module) for module in GLOBAL_RNG_EXEMPT_MODULES}
    )


INTERFACE_ROOT = SOURCE_ROOT / "interface"
CONCRETE_DISTANCE_CALCULATOR_NAMES = frozenset(
    {
        "WassersteinDistanceCalculator",
        "JensenShannonDistanceCalculator",
        "CosineHistogramDistanceCalculator",
        "wasserstein_distance_calculator",
        "jensen_shannon_distance_calculator",
        "cosine_histogram_distance_calculator",
    }
)


def _from_import_module(node: ast.ImportFrom) -> str:
    return node.module or ""


def _from_import_names(node: ast.ImportFrom) -> List[str]:
    return [f"{_from_import_module(node)}.{alias.name}" for alias in node.names]


def _plain_import_names(node: ast.Import) -> List[str]:
    return [alias.name for alias in node.names]


def _imported_names(node: Union[ast.Import, ast.ImportFrom]) -> List[str]:
    return _from_import_names(node) if isinstance(node, ast.ImportFrom) else _plain_import_names(node)


def _names_any_of(forbidden: FrozenSet[str], imported: str) -> bool:
    return not forbidden.isdisjoint(imported.split("."))


def _imports_naming_in(root: Path, path: Path, forbidden: FrozenSet[str]) -> List[str]:
    return [
        f"{_located(root, path, node.lineno)} {imported}"
        for node in _of_types(_walked(_parsed(path)), (ast.Import, ast.ImportFrom))
        for imported in _imported_names(node)
        if _names_any_of(forbidden, imported)
    ]


def _imports_naming(root: Path, forbidden: FrozenSet[str]) -> List[str]:
    return [found for path in _python_modules(root) for found in _imports_naming_in(root, path, forbidden)]


def _concrete_distance_imports(root: Path) -> List[str]:
    return _imports_naming(root, CONCRETE_DISTANCE_CALCULATOR_NAMES)


def test_should_import_no_concrete_distance_calculator_when_scanning_interface_modules():
    assert_that(_concrete_distance_imports(INTERFACE_ROOT)).is_empty()


def test_should_scan_the_api_composition_root_when_listing_interface_modules():
    assert_that(_python_modules(INTERFACE_ROOT)).contains(INTERFACE_ROOT / "api" / "main.py")


INFRASTRUCTURE_ROOT = SOURCE_ROOT / "infrastructure"
DATASET_REPOSITORY_PORT = "DatasetRepository"


def _base_names(class_node: ast.ClassDef) -> List[str]:
    return [ast.unparse(base).rsplit(".", 1)[-1] for base in class_node.bases]


def _implementations_in(path: Path, port: str) -> List[str]:
    return [
        class_node.name
        for class_node in _of_types(_walked(_parsed(path)), (ast.ClassDef,))
        if port in _base_names(class_node)
    ]


def _implementation_classes_and_modules(root: Path, port: str) -> FrozenSet[str]:
    return frozenset(
        name
        for path in _python_modules(root)
        for class_name in _implementations_in(path, port)
        for name in (class_name, path.stem)
    )


def _bound_name(value: Optional[ast.expr]) -> str:
    if isinstance(value, (ast.Name, ast.Attribute)):
        return ast.unparse(value).rsplit(".", 1)[-1]
    return ""


def _assignment_targets(node: Union[ast.Assign, ast.AnnAssign]) -> List[ast.expr]:
    return node.targets if isinstance(node, ast.Assign) else [node.target]


def _assigned_aliases(node: Union[ast.Assign, ast.AnnAssign], names: FrozenSet[str]) -> List[str]:
    if _bound_name(node.value) not in names:
        return []
    return [target.id for target in _assignment_targets(node) if isinstance(target, ast.Name)]


def _imported_aliases(node: Union[ast.Import, ast.ImportFrom], names: FrozenSet[str]) -> List[str]:
    return [
        alias.asname
        for alias, imported in zip(node.names, _imported_names(node), strict=True)
        if alias.asname and _names_any_of(names, imported)
    ]


def _statement_aliases(statement: ast.stmt, names: FrozenSet[str]) -> List[str]:
    if isinstance(statement, (ast.Assign, ast.AnnAssign)):
        return _assigned_aliases(statement, names)
    if isinstance(statement, (ast.Import, ast.ImportFrom)):
        return _imported_aliases(statement, names)
    return []


def _module_level_aliases(root: Path, names: FrozenSet[str]) -> FrozenSet[str]:
    return frozenset(
        alias
        for path in _python_modules(root)
        for statement in _parsed(path).body
        for alias in _statement_aliases(statement, names)
    )


def _with_module_level_aliases(root: Path, names: FrozenSet[str]) -> FrozenSet[str]:
    widened = names | _module_level_aliases(root, names)
    return names if widened == names else _with_module_level_aliases(root, widened)


def _implementation_names(root: Path, port: str) -> FrozenSet[str]:
    return _with_module_level_aliases(root, _implementation_classes_and_modules(root, port))


def _dataset_adapter_imports(root: Path, infrastructure_root: Path = INFRASTRUCTURE_ROOT) -> List[str]:
    return _imports_naming(root, _implementation_names(infrastructure_root, DATASET_REPOSITORY_PORT))


def test_should_import_no_dataset_adapter_when_scanning_interface_modules():
    assert_that(_dataset_adapter_imports(INTERFACE_ROOT)).is_empty()


def test_should_name_every_dataset_adapter_and_its_module_when_listing_dataset_repository_implementations():
    assert_that(_implementation_names(INFRASTRUCTURE_ROOT, DATASET_REPOSITORY_PORT)).contains(
        "AGNewsDatasetAdapter",
        "ag_news_dataset_adapter",
        "IMDBDatasetAdapter",
        "imdb_dataset_adapter",
        "NewsgroupsDatasetAdapter",
        "newsgroups_dataset_adapter",
        "DocumentCorpusDatasetAdapter",
        "document_corpus_dataset_adapter",
        "InMemoryDatasetRepository",
        "in_memory_dataset_repository",
    )


def test_should_leave_the_dataset_registry_unnamed_when_listing_dataset_repository_implementations():
    assert_that(_implementation_names(INFRASTRUCTURE_ROOT, DATASET_REPOSITORY_PORT)).does_not_contain(
        "dataset_registry"
    )


PLANTED_HELPERS = "planted_helpers.py"
PLANTED_TESTS = "test_planted.py"
PLANTED_HELPER_MODULE = """\
import numpy as np


def check_planted_value(value):
    np.random.seed(0)
    assert value


def test_named_helper_outside_a_test_module(flag):
    assert flag
"""
PLANTED_TEST_MODULE = """\
import random

import numpy as np
import numpy.random as numpy_random_alias
import pytest
from assertpy import assert_that
from numpy import random as numpy_random
from numpy.random import default_rng, randn


def _hidden_check(value, mock):
    assert value
    mock.assert_called_once_with(value)


def _hidden_returned_check(value):
    return assert_that(value).is_true()


def _swallow_an_expected_error():
    with pytest.raises(ValueError):
        raise ValueError


def test_planted_without_the_prefix(mock):
    _hidden_check(1, mock)


def test_should_exceed_the_ceiling_when_planted(mock):
    assert mock
    mock.assert_called_once_with(1)
    with pytest.raises(ValueError):
        raise ValueError


def test_should_check_only_bare_calls_when_planted(mock):
    mock.assert_called_once()
    assert mock.called


def test_should_check_a_call_argument_when_planted(mock):
    mock.assert_called_once()
    mock.assert_called_once_with(1)


def test_should_draw_seeded_numbers_when_planted(rng: np.random.Generator):
    assert np.random.default_rng(0).normal() != rng.uniform() + default_rng(1).random()
    random.Random(0).shuffle([1, 2])


def test_should_draw_from_the_global_generator_when_planted():
    assert np.random.normal() is not None


def test_should_draw_from_an_unlisted_global_function_when_planted():
    assert np.random.standard_normal() is not None


def test_should_draw_from_an_unseeded_generator_when_planted():
    assert np.random.default_rng().normal() is not None


class TestPlanted:
    def _hidden_method_check(self, checked):
        assert checked

    def test_planted_method_without_the_prefix(self):
        self._hidden_method_check(1)

    def test_should_exceed_the_ceiling_in_a_class_when_planted(self, mock):
        assert mock
        assert_that(mock).is_not_none()
        pytest.raises(ValueError, int, "x")

    def test_should_check_only_the_called_flag_in_a_class_when_planted(self, mock):
        assert_that(mock.called).is_true()
        assert mock.called is True
"""


PLANTED_INTERFACE = "planted_interface.py"
PLANTED_INTERFACE_MODULE = """\
import colors_of_meaning.infrastructure.ml.cosine_histogram_distance_calculator
import colors_of_meaning.infrastructure.ml.distance_calculator_factory
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.infrastructure.ml import jensen_shannon_distance_calculator
from colors_of_meaning.infrastructure.ml.distance_calculator_factory import create_distance_calculator
from colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator import (
    WassersteinDistanceCalculator,
)
from ..infrastructure.ml import wasserstein_distance_calculator
from ...infrastructure.ml.cosine_histogram_distance_calculator import *


def build_calculator():
    from ..infrastructure.ml.jensen_shannon_distance_calculator import JensenShannonDistanceCalculator as Calculator

    return Calculator
"""


PLANTED_DATASET_INTERFACE = "planted_dataset_interface.py"
PLANTED_DATASET_INTERFACE_MODULE = """\
import colors_of_meaning.infrastructure.dataset.dataset_registry
import colors_of_meaning.infrastructure.dataset.imdb_dataset_adapter
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from colors_of_meaning.infrastructure.dataset import newsgroups_dataset_adapter
from colors_of_meaning.infrastructure.dataset.ag_news_dataset_adapter import (
    AGNewsDatasetAdapter,
)
from colors_of_meaning.infrastructure.dataset.dataset_registry import create_dataset_repository
from colors_of_meaning.infrastructure.dataset.seeded_sampler import seeded_subsample
from ..infrastructure.dataset import document_corpus_dataset_adapter
from ...infrastructure.persistence.in_memory.in_memory_dataset_repository import *


def build_corpus():
    from ..infrastructure.dataset.document_corpus_dataset_adapter import DocumentCorpusDatasetAdapter as Corpus

    return Corpus
"""


PLANTED_MODULES = {
    PLANTED_HELPERS: PLANTED_HELPER_MODULE,
    PLANTED_TESTS: PLANTED_TEST_MODULE,
    PLANTED_INTERFACE: PLANTED_INTERFACE_MODULE,
    PLANTED_DATASET_INTERFACE: PLANTED_DATASET_INTERFACE_MODULE,
}


def _planted_suite(root: Path) -> Path:
    for name, source in PLANTED_MODULES.items():
        (root / name).write_text(source, encoding="utf-8")
    return root


def _planted_line(module_name: str, fragment: str) -> int:
    lines = PLANTED_MODULES[module_name].splitlines()
    return next(number for number, line in enumerate(lines, start=1) if fragment in line)


def _planted_location(module_name: str, fragment: str) -> str:
    return f"{module_name}:{_planted_line(module_name, fragment)}"


def _planted_test(name: str) -> str:
    return f"{_planted_location(PLANTED_TESTS, f'def {name}(')} {name}"


def test_should_flag_only_the_planted_misnamed_tests_when_scanning_a_planted_suite(tmp_path: Path):
    assert_that(_misnamed_tests(_planted_suite(tmp_path))).is_equal_to(
        [
            _planted_test("test_planted_without_the_prefix"),
            _planted_test("test_planted_method_without_the_prefix"),
        ]
    )


def test_should_flag_only_the_planted_hidden_assertions_when_scanning_a_planted_suite(tmp_path: Path):
    assert_that(_hidden_assertions(_planted_suite(tmp_path))).is_equal_to(
        [
            _planted_location(PLANTED_HELPERS, "assert value"),
            _planted_location(PLANTED_HELPERS, "assert flag"),
            _planted_location(PLANTED_TESTS, "assert value"),
            _planted_location(PLANTED_TESTS, "mock.assert_called_once_with(value)"),
            _planted_location(PLANTED_TESTS, "return assert_that(value)"),
            _planted_location(PLANTED_TESTS, "assert checked"),
        ]
    )


def test_should_flag_only_the_planted_over_checked_tests_when_scanning_a_planted_suite(tmp_path: Path):
    assert_that(_over_checked_tests(_planted_suite(tmp_path))).is_equal_to(
        [
            _planted_test("test_should_exceed_the_ceiling_when_planted"),
            _planted_test("test_should_exceed_the_ceiling_in_a_class_when_planted"),
        ]
    )


def test_should_flag_only_the_planted_bare_call_tests_when_scanning_a_planted_suite(tmp_path: Path):
    assert_that(_bare_call_tests(_planted_suite(tmp_path))).is_equal_to(
        [
            _planted_test("test_should_check_only_bare_calls_when_planted"),
            _planted_test("test_should_check_only_the_called_flag_in_a_class_when_planted"),
        ]
    )


def test_should_flag_only_the_planted_global_draws_when_scanning_a_planted_suite(tmp_path: Path):
    assert_that(_global_rng_draws(_planted_suite(tmp_path))).is_equal_to(
        [
            f"{_planted_location(PLANTED_HELPERS, 'np.random.seed(0)')} seed",
            f"{_planted_location(PLANTED_TESTS, 'import numpy.random as')} {NUMPY_RANDOM_MODULE}",
            f"{_planted_location(PLANTED_TESTS, 'from numpy import random')} {NUMPY_RANDOM_MODULE}",
            f"{_planted_location(PLANTED_TESTS, 'import default_rng, randn')} randn",
            f"{_planted_location(PLANTED_TESTS, 'np.random.normal()')} normal",
            f"{_planted_location(PLANTED_TESTS, 'np.random.standard_normal()')} standard_normal",
            f"{_planted_location(PLANTED_TESTS, 'np.random.default_rng()')} np.random.default_rng()",
        ]
    )


def _planted_interface_import(fragment: str, imported: str) -> str:
    return f"{_planted_location(PLANTED_INTERFACE, fragment)} {imported}"


def test_should_flag_only_the_planted_concrete_distance_imports_when_scanning_a_planted_suite(tmp_path: Path):
    assert_that(_concrete_distance_imports(_planted_suite(tmp_path))).is_equal_to(
        [
            _planted_interface_import(
                "import colors_of_meaning.infrastructure.ml.cosine",
                "colors_of_meaning.infrastructure.ml.cosine_histogram_distance_calculator",
            ),
            _planted_interface_import(
                "from colors_of_meaning.infrastructure.ml import jensen",
                "colors_of_meaning.infrastructure.ml.jensen_shannon_distance_calculator",
            ),
            _planted_interface_import(
                "wasserstein_distance_calculator import (",
                "colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator.WassersteinDistanceCalculator",
            ),
            _planted_interface_import(
                "from ..infrastructure.ml import wasserstein",
                "infrastructure.ml.wasserstein_distance_calculator",
            ),
            _planted_interface_import(
                "from ...infrastructure.ml.cosine",
                "infrastructure.ml.cosine_histogram_distance_calculator.*",
            ),
            _planted_interface_import(
                "import JensenShannonDistanceCalculator as Calculator",
                "infrastructure.ml.jensen_shannon_distance_calculator.JensenShannonDistanceCalculator",
            ),
        ]
    )


def _planted_dataset_import(fragment: str, imported: str) -> str:
    return f"{_planted_location(PLANTED_DATASET_INTERFACE, fragment)} {imported}"


def test_should_flag_only_the_planted_dataset_adapter_imports_when_scanning_a_planted_suite(tmp_path: Path):
    assert_that(_dataset_adapter_imports(_planted_suite(tmp_path))).is_equal_to(
        [
            _planted_dataset_import(
                "import colors_of_meaning.infrastructure.dataset.imdb",
                "colors_of_meaning.infrastructure.dataset.imdb_dataset_adapter",
            ),
            _planted_dataset_import(
                "from colors_of_meaning.infrastructure.dataset import newsgroups",
                "colors_of_meaning.infrastructure.dataset.newsgroups_dataset_adapter",
            ),
            _planted_dataset_import(
                "ag_news_dataset_adapter import (",
                "colors_of_meaning.infrastructure.dataset.ag_news_dataset_adapter.AGNewsDatasetAdapter",
            ),
            _planted_dataset_import(
                "from ..infrastructure.dataset import document_corpus",
                "infrastructure.dataset.document_corpus_dataset_adapter",
            ),
            _planted_dataset_import(
                "in_memory_dataset_repository import *",
                "infrastructure.persistence.in_memory.in_memory_dataset_repository.*",
            ),
            _planted_dataset_import(
                "import DocumentCorpusDatasetAdapter as Corpus",
                "infrastructure.dataset.document_corpus_dataset_adapter.DocumentCorpusDatasetAdapter",
            ),
        ]
    )


PLANTED_ALIAS_INFRASTRUCTURE_MODULES = {
    "planted_adapter.py": """\
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository


class PlantedAdapter(DatasetRepository):
    pass
""",
    "planted_registry.py": """\
from typing import Type

from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from . import planted_adapter as adapter_module
from .planted_adapter import PlantedAdapter
from .planted_adapter import PlantedAdapter as ImportedAlias

AssignedAlias = PlantedAdapter
AnnotatedAlias: Type[DatasetRepository] = PlantedAdapter
ChainedAlias = AssignedAlias
QualifiedAlias = adapter_module.PlantedAdapter
PLANTED_ADAPTERS = {"planted": PlantedAdapter}
UNBOUND_ADAPTER: Type[DatasetRepository]


def create_planted_repository():
    planted_type = PlantedAdapter
    return planted_type()
""",
}
PLANTED_ALIAS_INTERFACE = "planted_alias_interface.py"
PLANTED_ALIAS_INTERFACE_MODULES = {
    PLANTED_ALIAS_INTERFACE: """\
import colors_of_meaning.infrastructure.planted_registry
from colors_of_meaning.infrastructure.planted_registry import ImportedAlias
from colors_of_meaning.infrastructure.planted_registry import adapter_module
from colors_of_meaning.infrastructure.planted_registry import AssignedAlias
from colors_of_meaning.infrastructure.planted_registry import AnnotatedAlias
from colors_of_meaning.infrastructure.planted_registry import ChainedAlias
from colors_of_meaning.infrastructure.planted_registry import QualifiedAlias
from colors_of_meaning.infrastructure.planted_registry import PLANTED_ADAPTERS
from colors_of_meaning.infrastructure.planted_registry import UNBOUND_ADAPTER
from colors_of_meaning.infrastructure.planted_registry import create_planted_repository
""",
}
PLANTED_ADAPTER_ALIASES = (
    "ImportedAlias",
    "adapter_module",
    "AssignedAlias",
    "AnnotatedAlias",
    "ChainedAlias",
    "QualifiedAlias",
)


def _planted_tree(root: Path, modules: Dict[str, str]) -> Path:
    root.mkdir()
    for name, source in modules.items():
        (root / name).write_text(source, encoding="utf-8")
    return root


def _planted_alias_import(alias: str) -> str:
    lines = PLANTED_ALIAS_INTERFACE_MODULES[PLANTED_ALIAS_INTERFACE].splitlines()
    line = next(number for number, text in enumerate(lines, start=1) if text.endswith(f" import {alias}"))
    return f"{PLANTED_ALIAS_INTERFACE}:{line} colors_of_meaning.infrastructure.planted_registry.{alias}"


def test_should_flag_only_the_imports_of_adapter_aliases_when_scanning_a_planted_aliasing_registry(tmp_path: Path):
    flagged = _dataset_adapter_imports(
        _planted_tree(tmp_path / "interface", PLANTED_ALIAS_INTERFACE_MODULES),
        _planted_tree(tmp_path / "infrastructure", PLANTED_ALIAS_INFRASTRUCTURE_MODULES),
    )

    assert_that(flagged).is_equal_to([_planted_alias_import(alias) for alias in PLANTED_ADAPTER_ALIASES])


ARG_CONFIG_TYPE = type(tyro.conf.arg())


@dataclass
class PlantedNestedArgs:
    value: int = 0


@dataclass
class PlantedCliArgs:
    plain: int = 0
    described: Annotated[int, tyro.conf.arg(help="described")] = 0
    config_backed: Annotated[FromConfig[int], ConfigPath("training.seed")] = None
    renamed: Annotated[int, tyro.conf.arg(name="other")] = 0
    aliased: Annotated[int, tyro.conf.arg(aliases=("-a",))] = 0
    nested: PlantedNestedArgs = field(default_factory=PlantedNestedArgs)
    nested_in_a_list: List[PlantedNestedArgs] = field(default_factory=list)


def _run_cli_args_names(path: Path) -> List[str]:
    return [
        ast.unparse(node.args[1])
        for guard in _main_guards(path)
        for node in ast.walk(guard)
        if _is_call_to(node, "run_cli")
    ]


def _cli_args_types() -> List[type]:
    return [
        getattr(importlib.import_module(f"{CLI_PACKAGE}.{path.stem}"), args_name)  # nosemgrep
        for path in sorted(CLI_ROOT.glob("*.py"))
        for args_name in _run_cli_args_names(path)
    ]


def _annotation_parts(hint: object) -> List[object]:
    return [hint, *(part for argument in get_args(hint) for part in _annotation_parts(argument))]


def _renames_its_flag(part: object) -> bool:
    return isinstance(part, ARG_CONFIG_TYPE) and part.name is not None


def _aliases_its_flag(part: object) -> bool:
    return isinstance(part, ARG_CONFIG_TYPE) and bool(part.aliases)


def _is_nested_dataclass(part: object) -> bool:
    return isinstance(part, type) and dataclasses.is_dataclass(part)


UNRENDERABLE_FIELD_DETECTORS: Tuple[Tuple[str, Callable[[object], bool]], ...] = (
    ("renamed flag", _renames_its_flag),
    ("aliased flag", _aliases_its_flag),
    ("nested dataclass", _is_nested_dataclass),
)


def _holds_a_part(hint: object, detects: Callable[[object], bool]) -> bool:
    return any(detects(part) for part in _annotation_parts(hint))


def _field_problems(args_type: type, field_name: str, hint: object) -> List[str]:
    return [
        f"{args_type.__name__}.{field_name}: {problem}"
        for problem, detects in UNRENDERABLE_FIELD_DETECTORS
        if _holds_a_part(hint, detects)
    ]


def _unrenderable_fields(args_type: type) -> List[str]:
    return [
        problem
        for field_name, hint in get_type_hints(args_type, include_extras=True).items()
        for problem in _field_problems(args_type, field_name, hint)
    ]


def test_should_find_the_args_type_of_every_cli_when_reading_their_run_cli_guards():
    assert_that(_cli_args_types()).is_length(CLI_ENTRY_POINT_COUNT)


def test_should_give_every_cli_flag_its_fields_own_name_without_nesting_when_scanning_cli_args():
    assert_that([problem for args_type in _cli_args_types() for problem in _unrenderable_fields(args_type)]).is_empty()


def test_should_flag_only_the_planted_renamed_aliased_and_nested_fields_when_scanning_planted_args():
    assert_that(_unrenderable_fields(PlantedCliArgs)).is_equal_to(
        [
            "PlantedCliArgs.renamed: renamed flag",
            "PlantedCliArgs.aliased: aliased flag",
            "PlantedCliArgs.nested: nested dataclass",
            "PlantedCliArgs.nested_in_a_list: nested dataclass",
        ]
    )
