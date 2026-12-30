import ast
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def _tree(relative_path: str) -> ast.Module:
    return ast.parse((ROOT / relative_path).read_text(encoding="utf-8"))


def _load_function(relative_path: str, function_name: str):
    node = next(
        item
        for item in _tree(relative_path).body
        if isinstance(item, ast.FunctionDef) and item.name == function_name
    )
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), relative_path, "exec"), namespace)
    return namespace[function_name]


def _constant_value(relative_path: str, constant_name: str):
    for node in _tree(relative_path).body:
        if isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == constant_name for target in node.targets):
                return ast.literal_eval(node.value)
    raise AssertionError(f"{constant_name} is not defined in {relative_path}")


def test_default_diameter_matches_paper():
    assert _constant_value("src/graph_guided_verification.py", "DEFAULT_DIAMETER_THRESHOLD") == 3

    graph_tree = _tree("src/graph_guided_verification.py")
    graph_class = next(
        node for node in graph_tree.body if isinstance(node, ast.ClassDef) and node.name == "GraphGuidedVerifier"
    )
    initializer = next(
        node for node in graph_class.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    assert isinstance(initializer.args.defaults[0], ast.Name)
    assert initializer.args.defaults[0].id == "DEFAULT_DIAMETER_THRESHOLD"

    workflow_tree = _tree("src/workflow.py")
    diameter_argument = next(
        node
        for node in ast.walk(workflow_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "--diameter_threshold"
    )
    default = next(keyword.value for keyword in diameter_argument.keywords if keyword.arg == "default")
    assert isinstance(default, ast.Name)
    assert default.id == "DEFAULT_DIAMETER_THRESHOLD"

    workflow_config = next(
        node for node in workflow_tree.body if isinstance(node, ast.ClassDef) and node.name == "WorkflowConfig"
    )
    config_default = next(
        node.value
        for node in workflow_config.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "diameter_threshold"
    )
    assert isinstance(config_default, ast.Name)
    assert config_default.id == "DEFAULT_DIAMETER_THRESHOLD"


def test_conflicting_evidence_maps_to_nei():
    normalize_label_3class = _load_function("evaluate.py", "normalize_label_3class")
    assert normalize_label_3class("Conflicting Evidence") == "not enough evidence"


def test_readme_uses_canonical_benchmark_name():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "FastFact-Sent" in readme
    assert "FaStfact-Sent" not in readme


def test_citation_uses_canonical_author_order():
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert citation["cff-version"] == "1.2.0"
    assert citation["repository-code"] == "https://github.com/einwangxm/elementcheck"
    authors = [f"{author['given-names']} {author['family-names']}" for author in citation["authors"]]
    assert citation["preferred-citation"]["authors"] == citation["authors"]
    assert citation["preferred-citation"]["doi"] == "10.18653/2026.findings-emnlp.868"
    assert authors == [
        "Xinming Wang",
        "Haoran Du",
        "Yi Chen",
        "Xueqing Chen",
        "Jian Xu",
        "Hong-Ming Yang",
        "Han Hu",
        "Yulong Chen",
        "Cheng-Lin Liu",
        "Xu-Yao Zhang",
    ]


def test_public_release_files_are_consistent():
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "2026 ElementCheck authors" in license_text
    assert "https://github.com/einwangxm/elementcheck" in readme
    assert "anonymous.4open.science" not in readme


def test_import_does_not_download_nltk_data():
    tree = _tree("src/get_evidence_v2.py")
    top_level_calls = [
        node
        for statement in tree.body
        for node in ast.walk(statement)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "nltk"
        and node.func.attr == "download"
    ]
    assert top_level_calls == []
