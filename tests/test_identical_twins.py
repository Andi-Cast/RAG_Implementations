from rag.db.client import get_connection
from rag.eval.harness import find_identical_twins
from rag.retrieval.dense import naive_dense_retrieve
from rag.retrieval.sparse_bm25 import sparse_retrieve


def _a_chunk_with_twins():
    conn = get_connection()
    row = conn.execute(
        """
        SELECT c.chunk_id, c.person_id, c.text
        FROM chunks c
        JOIN chunks d
          ON d.person_id = c.person_id AND d.text = c.text AND d.chunk_id <> c.chunk_id
        WHERE c.section = 'ALLERGIES'
        ORDER BY c.chunk_id
        LIMIT 1
        """
    ).fetchone()
    conn.close()
    assert row is not None, "expected at least one repeated ALLERGIES chunk in the corpus"
    return row


def test_find_identical_twins_maps_same_text_same_person_chunks_to_gold():
    gold_id, person_id, _text = _a_chunk_with_twins()
    twin_to_gold = find_identical_twins([gold_id])

    assert len(twin_to_gold) > 0
    assert gold_id not in twin_to_gold
    assert set(twin_to_gold.values()) == {gold_id}

    conn = get_connection()
    rows = conn.execute(
        "SELECT person_id, text FROM chunks WHERE chunk_id = ANY(%s)",
        (list(twin_to_gold),),
    ).fetchall()
    gold_text = conn.execute("SELECT text FROM chunks WHERE chunk_id = %s", (gold_id,)).fetchone()[0]
    conn.close()
    assert all(pid == person_id and text == gold_text for pid, text in rows)


def test_tied_chunks_come_back_in_chunk_id_order():
    _gold_id, person_id, text = _a_chunk_with_twins()

    for retrieve in (naive_dense_retrieve, sparse_retrieve):
        results = retrieve(text, user_clearance="restricted", person_id=person_id, k=50)
        conn = get_connection()
        same_text = [
            r[0]
            for r in conn.execute(
                "SELECT chunk_id, text FROM chunks WHERE chunk_id = ANY(%s)", (results,)
            ).fetchall()
            if r[1] == text
        ]
        conn.close()
        tied_in_result_order = [cid for cid in results if cid in set(same_text)]
        assert len(tied_in_result_order) > 1
        assert tied_in_result_order == sorted(tied_in_result_order), retrieve.__name__
