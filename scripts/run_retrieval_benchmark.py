import json
import sys

from rag.eval.harness import run_retrieval_eval
from rag.observability.tracing import get_langfuse
from rag.retrieval.dense import naive_dense_retrieve
from rag.retrieval.hybrid import hybrid_retrieve
from rag.retrieval.rerank import cross_encoder_rerank

GOLD_SET_PATH = "data/gold/gold_set.json"

LADDER = [
    ("Naive dense (baseline)", naive_dense_retrieve),
    ("Hybrid (dense + keyword, RRF)", hybrid_retrieve),
    ("+ Cross-encoder rerank", cross_encoder_rerank),
]

SCOPES = [("person-scoped", True), ("unscoped", False)]


def twin_scoring_enabled(args: list[str]) -> bool:
    return "--exact-id" not in args


def format_table(first_header: str, rows: list[tuple[str, dict[str, float]]]) -> str:
    lines = [f"| {first_header} | Recall@10 | MRR | nDCG@10 |", "|---|---|---|---|"]
    for name, scores in rows:
        lines.append(
            f"| {name} | {scores['recall_at_10']:.3f} | {scores['mrr']:.3f} | {scores['ndcg_at_10']:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    count_identical_twins = twin_scoring_enabled(sys.argv[1:])
    scoring = "twin-aware scoring" if count_identical_twins else "exact chunk_id scoring"

    with open(GOLD_SET_PATH) as f:
        gold_set = json.load(f)["queries"]

    try:
        for scope_name, scope_to_person in SCOPES:
            ladder_rows = []
            for name, retrieve_fn in LADDER:
                print(f"running {name}, {scope_name} ...", file=sys.stderr, flush=True)
                scores = run_retrieval_eval(
                    gold_set=gold_set,
                    retrieve_fn=retrieve_fn,
                    user_clearance="restricted",
                    scope_to_person=scope_to_person,
                    count_identical_twins=count_identical_twins,
                )
                ladder_rows.append((name, scores))

            print(f"running RBAC internal, {scope_name} ...", file=sys.stderr, flush=True)
            internal_scores = run_retrieval_eval(
                gold_set=gold_set,
                retrieve_fn=naive_dense_retrieve,
                user_clearance="internal",
                scope_to_person=scope_to_person,
                count_identical_twins=count_identical_twins,
            )
            rbac_rows = [
                ("`restricted` (sees everything)", ladder_rows[0][1]),
                ("`internal` (can't see `restricted`-tier chunks)", internal_scores),
            ]

            print(f"### Retrieval ladder, {scope_name} ({len(gold_set)} queries, {scoring})\n")
            print(format_table("Technique", ladder_rows))
            print(f"\n### RBAC pre-filter, naive dense, {scope_name} ({scoring})\n")
            print(format_table("Clearance", rbac_rows))
            print(flush=True)
    finally:
        get_langfuse().flush()


if __name__ == "__main__":
    main()
