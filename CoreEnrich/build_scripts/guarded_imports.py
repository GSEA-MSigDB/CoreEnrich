"""Find imports PyInstaller static analysis cannot see.

PyInstaller only follows import statements it can resolve without executing code.
This module AST-walks source trees for:

* imports not at module top level (functions, methods, branches, try blocks)
* ``importlib.import_module("pkg")`` and ``from importlib import import_module``
  followed by ``import_module("pkg")``, including calls at module scope
* ``__import__("pkg")`` with a string literal

Use the results as ``Analysis(..., hiddenimports=...)`` and/or PyInstaller hook
``hiddenimports`` globals. Stdlib and build-only modules are filtered out.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Iterable

_BUILD_ONLY_PREFIXES = (
    "PyInstaller",
    "build_utils",
    "guarded_imports",
    "scan_try_imports",
)

_STDLIB = set(getattr(sys, "stdlib_module_names", ()))

_DEFAULT_LOCAL_PACKAGES = ("coreenrich",)


def _is_build_only(module: str) -> bool:
    return any(
        module == prefix or module.startswith(prefix + ".")
        for prefix in _BUILD_ONLY_PREFIXES
    )


def _is_stdlib(module: str) -> bool:
    return module.split(".", 1)[0] in _STDLIB


def _is_type_checking(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Name)
        and node.id == "TYPE_CHECKING"
    ) or (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "typing"
        and node.attr == "TYPE_CHECKING"
    )


def _is_type_checking_if(node: ast.If) -> bool:
    return _is_type_checking(node.test)


def _module_from_import(node: ast.Import | ast.ImportFrom) -> set[str]:
    if isinstance(node, ast.Import):
        return {alias.name for alias in node.names}
    if node.module:
        return {node.module}
    return set()


def _module_from_string_arg(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _remember_importlib_aliases(
    node: ast.AST,
    modules: set[str],
    functions: set[str],
) -> None:
    """Remember local names that call ``importlib.import_module``."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == "importlib":
                modules.add(alias.asname or alias.name)
        return
    if isinstance(node, ast.ImportFrom) and node.module == "importlib":
        for alias in node.names:
            if alias.name == "import_module":
                functions.add(alias.asname or alias.name)


def _dynamic_import_target(
    node: ast.Call,
    modules: set[str],
    functions: set[str],
) -> str | None:
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "import_module":
        if isinstance(func.value, ast.Name) and func.value.id in modules and node.args:
            return _module_from_string_arg(node.args[0])
        return None
    if isinstance(func, ast.Name) and node.args:
        if func.id in functions or func.id == "__import__":
            return _module_from_string_arg(node.args[0])
    return None


def _iter_python_files(paths: Iterable[Path]) -> list[Path]:
    out: list[Path] = []
    for path in paths:
        if not path.exists():
            continue
        if path.is_file() and path.suffix == ".py":
            out.append(path)
        elif path.is_dir():
            out.extend(sorted(path.rglob("*.py")))
    return out


def collect_deferred_imports(paths: Iterable[Path]) -> dict[str, set[str]]:
    """Return ``{filepath: {dotted module names not imported at module scope}}``."""
    by_file: dict[str, set[str]] = {}

    for py_path in _iter_python_files(paths):
        try:
            source = py_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_path))
        except (OSError, SyntaxError) as exc:
            print(f"WARNING: skip {py_path}: {exc}", file=sys.stderr)
            continue

        found: set[str] = set()

        importlib_modules = {"importlib"}
        import_module_names: set[str] = set()

        class _Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self._depth = 0

            def _record(self, node: ast.Import | ast.ImportFrom) -> None:
                _remember_importlib_aliases(
                    node, importlib_modules, import_module_names
                )
                if self._depth > 0:
                    found.update(_module_from_import(node))

            def visit_Module(self, node: ast.Module) -> None:
                for stmt in node.body:
                    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                        _remember_importlib_aliases(
                            stmt, importlib_modules, import_module_names
                        )
                        continue
                    if isinstance(stmt, ast.If) and _is_type_checking_if(stmt):
                        continue
                    self.visit(stmt)

            def visit_Import(self, node: ast.Import) -> None:
                self._record(node)

            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                self._record(node)

            def visit_If(self, node: ast.If) -> None:
                if _is_type_checking_if(node):
                    return
                self._visit_nested(node)

            def _visit_nested(self, node: ast.AST) -> None:
                self._depth += 1
                self.generic_visit(node)
                self._depth -= 1

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self._visit_nested(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self._visit_nested(node)

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                self._visit_nested(node)

            def visit_Try(self, node: ast.Try) -> None:
                self._visit_nested(node)

            def visit_With(self, node: ast.With) -> None:
                self._visit_nested(node)

            def visit_For(self, node: ast.For) -> None:
                self._visit_nested(node)

            def visit_While(self, node: ast.While) -> None:
                self._visit_nested(node)

            def visit_Call(self, node: ast.Call) -> None:
                mod = _dynamic_import_target(
                    node, importlib_modules, import_module_names
                )
                if mod:
                    found.add(mod)
                self.generic_visit(node)

        _Visitor().visit(tree)
        if found:
            by_file[str(py_path)] = found

    return by_file


def collect_try_block_imports(paths: Iterable[Path]) -> dict[str, set[str]]:
    """Legacy helper: imports that appear only inside ``try`` blocks."""
    by_file: dict[str, set[str]] = {}

    for py_path in _iter_python_files(paths):
        try:
            tree = ast.parse(
                py_path.read_text(encoding="utf-8"), filename=str(py_path))
        except (OSError, SyntaxError):
            continue

        found: set[str] = set()

        class _Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self._try_depth = 0

            def visit_Try(self, node: ast.Try) -> None:
                self._try_depth += 1
                self.generic_visit(node)
                self._try_depth -= 1

            def visit_Import(self, node: ast.Import) -> None:
                if self._try_depth:
                    found.update(_module_from_import(node))

            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                if self._try_depth:
                    found.update(_module_from_import(node))

        _Visitor().visit(tree)
        if found:
            by_file[str(py_path)] = found

    return by_file


def filter_runtime_modules(
    modules: Iterable[str],
    *,
    local_packages: tuple[str, ...] = _DEFAULT_LOCAL_PACKAGES,
) -> set[str]:
    out: set[str] = set()
    for mod in modules:
        if _is_stdlib(mod) or _is_build_only(mod):
            continue
        top = mod.split(".", 1)[0]
        if top in local_packages:
            continue
        out.add(mod)
    return out


def flatten_imports(by_file: dict[str, set[str]]) -> set[str]:
    out: set[str] = set()
    for modules in by_file.values():
        out.update(modules)
    return out


def third_party_deferred_imports(
    paths: Iterable[Path],
    *,
    local_packages: tuple[str, ...] = _DEFAULT_LOCAL_PACKAGES,
) -> set[str]:
    """Third-party modules imported outside module scope (PyInstaller blind spot)."""
    by_file = collect_deferred_imports(paths)
    return filter_runtime_modules(flatten_imports(by_file), local_packages=local_packages)


def runtime_scan_targets(spec_dir: Path, internals_dir: Path) -> list[Path]:
    targets: list[Path] = []
    if internals_dir.is_dir():
        targets.append(internals_dir)
    launcher = spec_dir / "lea_launcher.py"
    if launcher.is_file():
        targets.append(launcher)
    return targets
