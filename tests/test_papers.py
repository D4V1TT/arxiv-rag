from datetime import date

from arxiv_rag.papers import build_query, load, merge
from conftest import make_paper


def test_build_query_date_fields():
    q = build_query("cs.CL", date(2026, 12, 1), date(2026, 12, 15))
    assert q == "cat:cs.CL AND submittedDate:[202612010000 TO 202612152359]"
    assert "lastUpdatedDate:[2026" in build_query("cs.CL", date(2026, 12, 1), date(2026, 12, 15), "lastUpdatedDate")


def test_merge_adds_updates_and_skips(tmp_path):
    path = tmp_path / "papers.jsonl"
    a, b = make_paper("2612.00001", "A", "x"), make_paper("2612.00002", "B", "y")
    r = merge(path, [a, b, a]) # twice: cross-listed in two categories
    assert r.added == ["2612.00001", "2612.00002"] and r.unchanged == 1

    a2 = a.model_copy(update={"version":"v2", "abstract": "new abstract"})
    r = merge(path, [a2, b])
    assert r.updated == ["2612.00001"] and r.unchanged == 1
    assert load(path)["2612.00001"].abstract == "new abstract"

    r = merge(path, [a])
    assert r.updated == [] and load(path)["2612.00001"].version == "v2"


def test_merge_skips_old_unknown_papers(tmp_path):
    path = tmp_path / "papers.jsonl"
    old = make_paper("1706.03762", "Attention is all you need", "x", published="2017-06-12", version="v7")
    r = merge(path, [old], min_published="2026-11-01")
    assert r.skipped_old == 1 and not path.exists()
