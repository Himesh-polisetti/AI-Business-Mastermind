"""Update stale test expectations only; does not modify application source.

Usage from the AI Business Mastermind project root:
    python path/to/update_abm_test_contracts.py
"""
from pathlib import Path
import ast
import shutil
import tempfile

ROOT = Path.cwd()
ADAPTIVE = ROOT / "backend/tests/test_adaptive.py"
RELEVANCE = ROOT / "backend/tests/test_relevance_upgrade.py"
ROUTING = ROOT / "evaluations/test_llm_routing.py"


def replace_top_level_function(source, name, replacement):
    tree = ast.parse(source)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(nodes) != 1:
        raise ValueError(f"Expected exactly one top-level test named {name}.")
    node = nodes[0]
    if node.decorator_list:
        raise ValueError(f"Unexpected decorators on {name}; inspect manually.")
    lines = source.splitlines(keepends=True)
    return "".join(lines[:node.lineno - 1]) + replacement.strip() + "\n" + "".join(lines[node.end_lineno:])


def update_adaptive(source):
    return replace_top_level_function(source, "test_direct_bypasses_tools", '''
def test_direct_bypasses_tools(monkeypatch):
    generate=AsyncMock(side_effect=[
        {"content":json.dumps(decision())},{"content":"Hello! How can I help?"},
        {"content":'{"passes":true,"feedback":""}'},
    ])
    monkeypatch.setattr(router.OllamaService,'generate',generate)
    monkeypatch.setattr(nodes,'worker',AsyncMock(side_effect=AssertionError('No tools expected')))
    result=asyncio.run(business_graph.ainvoke({'question':'hello'}))
    assert result['route']=='direct' and result['routing_method']=='deterministic_direct'
    assert 'business' in result['final_answer']
    assert generate.await_count==0

    # A non-special-cased direct request must still use the model.
    llm_result=asyncio.run(business_graph.ainvoke({'question':'Tell me something encouraging about resilience in family enterprises'}))
    assert llm_result['final_answer']=='Hello! How can I help?'
    assert llm_result['routing_method']=='llm'
    assert [c.kwargs["purpose"] for c in generate.await_args_list]==["router","direct_chat","relevance_check"]
''')


def update_relevance(source):
    source = replace_top_level_function(source, "test_review_failure_is_not_verified", '''
def test_review_failure_is_not_verified(monkeypatch):
    ask=AsyncMock(side_effect=RuntimeError('offline'))
    monkeypatch.setattr(nodes, 'ask', ask)
    # A real candidate must exist to reach the semantic reviewer.
    result = asyncio.run(nodes.relevance_check({'question':'risks','route':'direct',
                           'final_answer':'Potential risks include supplier delays.'}))
    assert result == {'review_status':'unavailable','verified':False}
    ask.assert_awaited_once()
''')
    empty_test = "test_empty_answer_requests_repair_before_review"
    if not any(isinstance(n, ast.FunctionDef) and n.name == empty_test for n in ast.parse(source).body):
        source += '''

def test_empty_answer_requests_repair_before_review(monkeypatch):
    ask=AsyncMock(side_effect=AssertionError('Empty answer should be caught before LLM review.'))
    monkeypatch.setattr(nodes, 'ask', ask)
    result=asyncio.run(nodes.relevance_check({'question':'risks','route':'direct','final_answer':''}))
    assert result['review_status']=='revise'
    assert result['verified'] is False
    assert any('Empty answer' in error for error in result['quality_errors'])
    ask.assert_not_awaited()
'''
    return source


def update_routing(source):
    # Keep existing semantic routing, memory, schema, and source-policy tests.
    old_def = 'def test_every_message_uses_llm(self):'
    legacy_cases = 'for q in ("hello", "what is SWOT analysis", "can you help me start a bussiness",'
    if old_def in source:
        if legacy_cases not in source:
            raise ValueError("Unexpected evaluation test wording; no files will be changed.")
        source = source.replace(old_def, 'def test_unclassified_messages_use_llm(self):', 1)
        source = source.replace(legacy_cases, 'for q in ("can you help me start a bussiness",', 1)
    elif 'def test_unclassified_messages_use_llm(self):' not in source:
        raise ValueError("Cannot identify the routing evaluation contract.")

    # The compact schema assertion must exercise a request that actually hits the LLM.
    marker = '    def test_compact_schema_and_no_answer_from_router(self):'
    if marker not in source:
        raise ValueError("Cannot identify compact schema evaluation.")
    old = 'self.run_route({"question":"hello"}, reply())'
    new = 'self.run_route({"question":"a question with no old keywords"}, reply())'
    start = source.index(marker)
    end = source.find("\n    def ", start + len(marker))
    if end < 0:
        end = len(source)
    section = source[start:end]
    if old in section:
        section = section.replace(old, new, 1)
    elif new not in section:
        raise ValueError("Unexpected compact schema test version.")
    source = source[:start] + section + source[end:]

    if 'def test_deterministic_routes_skip_router(self):' not in source:
        marker = '    def test_llm_selection_not_keyword_restricted(self):'
        if marker not in source:
            raise ValueError("Cannot find evaluation insertion point.")
        source = source.replace(marker, '''    def test_deterministic_routes_skip_router(self):
        for q in ("hello", "what is SWOT analysis"):
            with self.subTest(q=q):
                mock = AsyncMock(side_effect=AssertionError("Unexpected LLM call"))
                with patch.object(router.OllamaService, "generate", mock):
                    r = asyncio.run(router.route({"question": q}))
                self.assertEqual(mock.await_count, 0)
                self.assertEqual(r["route"], "direct")
                self.assertEqual(r["routing_method"], "deterministic_direct")

''' + marker, 1)
    return source


def main():
    updates = {}
    for path, update in [(ADAPTIVE, update_adaptive), (RELEVANCE, update_relevance), (ROUTING, update_routing)]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run from the project root.")
        source = path.read_text(encoding="utf-8-sig")
        result = update(source)
        ast.parse(result, filename=str(path))
        updates[path] = (source, result)

    changed = [(path, result) for path, (source, result) in updates.items() if source != result]
    if not changed:
        print("Test contracts are already up to date.")
        return
    backup = Path(tempfile.mkdtemp(prefix="abm-test-contract-backup-"))
    for path, _ in changed:
        target = backup / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    for path, result in changed:
        path.write_text(result, encoding="utf-8")
        print("Updated:", path.relative_to(ROOT))
    print("Original test backups:", backup)
    print("Done. Application files were not changed.")


if __name__ == "__main__":
    main()
