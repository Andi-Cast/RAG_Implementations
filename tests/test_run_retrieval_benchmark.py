import importlib.util
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "run_retrieval_benchmark.py"
spec = importlib.util.spec_from_file_location("run_retrieval_benchmark", SCRIPT_PATH)
run_retrieval_benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_retrieval_benchmark)


def test_format_table_matches_readme_markdown():
    rows = [
        ("Naive dense", {"recall_at_10": 0.6544, "mrr": 0.49, "ndcg_at_10": 0.5}),
        ("Hybrid", {"recall_at_10": 0.8056, "mrr": 0.6681, "ndcg_at_10": 0.7}),
    ]
    assert run_retrieval_benchmark.format_table("Technique", rows) == (
        "| Technique | Recall@10 | MRR | nDCG@10 |\n"
        "|---|---|---|---|\n"
        "| Naive dense | 0.654 | 0.490 | 0.500 |\n"
        "| Hybrid | 0.806 | 0.668 | 0.700 |"
    )


def test_exact_id_flag_turns_off_twin_scoring():
    assert run_retrieval_benchmark.twin_scoring_enabled([]) is True
    assert run_retrieval_benchmark.twin_scoring_enabled(["--exact-id"]) is False
