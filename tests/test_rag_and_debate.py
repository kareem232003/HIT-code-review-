"""
Unit Tests for Call-Graph RAG Retriever, Multi-Agent Debate Engine, and Phase 4 Pipeline
"""

import os
import pytest
from src.rag.callgraph_rag import CallGraphRAGRetriever, extract_function_signatures
from src.llm.debate_engine import MultiAgentDebateEngine
from src.phase4_ai.evaluator import Phase4Evaluator
from src.phase4_ai.runner import Phase4Runner


def test_extract_function_signatures():
    code = """
def calculate_metrics(a, b):
    res = a + b
    return res

def process_data(items):
    return [calculate_metrics(x, 1) for x in items]
"""
    funcs = extract_function_signatures(code)
    assert len(funcs) == 2
    names = [f["name"] for f in funcs]
    assert "calculate_metrics" in names
    assert "process_data" in names


def test_callgraph_rag_retriever(tmp_path):
    retriever = CallGraphRAGRetriever()
    cg = retriever.extract_n_hop_call_graph("def foo(x): return x + 1", n_hops=2)
    assert "modified_functions" in cg
    assert len(cg["modified_functions"]) > 0

    pr = {
        "title": "Fix buffer connection pool leak",
        "body": "Resolves HTTP socket leak",
        "diff_code": "def close(): self.socket.close()",
        "repository_id": "repo_1"
    }
    payload = retriever.build_rag_context_payload(pr)
    assert "CALL-GRAPH N-HOP NEIGHBORHOOD" in payload
    assert "RAG-RETRIEVED HISTORICAL REVIEWS" in payload


def test_multi_agent_debate_engine():
    engine = MultiAgentDebateEngine()
    context = "PR Title: Fix crash\nDiff: + def fix(): pass"
    res = engine.run_pr_merge_debate(context, pr_id="pr_test_debate")
    assert "prediction" in res
    assert "confidence" in res
    assert "pro_argument" in res
    assert "anti_argument" in res


def test_phase4_evaluator_and_runner(tmp_path):
    evaluator = Phase4Evaluator()
    dataset = evaluator.load_ai_pr_dataset(sample_limit=2)
    assert len(dataset) > 0

    out_dir = str(tmp_path / "vis")
    metrics_path = str(tmp_path / "llm_metrics_p4.json")
    deliv_dir = str(tmp_path / "phase_4_deliverables")

    runner = Phase4Runner(
        output_dir=out_dir,
        metrics_output=metrics_path,
        deliverables_dir=deliv_dir
    )
    res = runner.run_phase4_pipeline(sample_limit=2)
    assert len(res) > 0
    assert os.path.exists(os.path.join(deliv_dir, "PHASE_4_REPORT.md"))
    assert os.path.exists(os.path.join(deliv_dir, "PHASE_4_REPORT.pdf"))
