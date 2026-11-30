from rag.retrieval.fusion_rrf import reciprocal_rank_fusion


def test_rrf_breaks_score_ties_by_chunk_id():
    assert reciprocal_rank_fusion([["b"], ["a"]], k=60, top_k=2) == ["a", "b"]
    assert reciprocal_rank_fusion([["a"], ["b"]], k=60, top_k=2) == ["a", "b"]


def test_rrf_higher_score_still_wins_over_chunk_id_order():
    assert reciprocal_rank_fusion([["z", "a"], ["z"]], k=60, top_k=2) == ["z", "a"]
