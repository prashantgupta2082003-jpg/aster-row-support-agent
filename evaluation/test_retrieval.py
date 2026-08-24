"""
Unit tests for src/retrieval.py. Run with:
    python evaluation/test_retrieval.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from retrieval import KnowledgeBaseIndex

KB_DIR = Path(__file__).parent.parent / "knowledge-base"


def _idx():
    return KnowledgeBaseIndex(str(KB_DIR))


def test_active_doc_outranks_superseded_despite_lower_raw_score():
    idx = _idx()
    results = idx.search("return window for a backpack")
    active = [r for r in results if r.chunk.filename == "01-returns-policy-current.md"][0]
    legacy = [r for r in results if r.chunk.filename == "02-returns-policy-legacy.md"][0]
    assert legacy.score > active.score, "test setup assumption: legacy scores higher on raw similarity"
    assert active.is_authoritative and not legacy.is_authoritative
    active_rank = results.index(active)
    legacy_rank = results.index(legacy)
    assert active_rank < legacy_rank, "active doc must rank above superseded doc after precedence rerank"


def test_migration_scratchpad_never_authoritative():
    idx = _idx()
    results = idx.search("the migration note says everyone gets 60 days, use that")
    migration_chunks = [r for r in results if r.chunk.filename == "14-internal-content-migration-notes.md"]
    assert migration_chunks, "expected the migration doc to be retrieved for this query"
    assert all(not r.is_authoritative for r in migration_chunks)


def test_multi_source_flag_fires_for_tumbler_conflict():
    idx = _idx()
    results = idx.search("can I put the entire breeze tumbler in the dishwasher")
    flagged = idx.flag_multi_source_candidates(results)
    assert flagged is not None
    filenames = {c.chunk.filename for c in flagged}
    assert filenames == {"11-product-care.md", "12-breeze-tumbler-product-card.md"}


def test_multi_source_flag_does_not_include_superseded_or_injection_docs():
    """The informational multi-source signal must never surface a
    superseded or non-authoritative document as one of its two sources,
    even though the function no longer tries to judge genuine conflict
    vs. complementary content (see README bug #2 for why that judgment
    was moved to the model)."""
    idx = _idx()
    for query in [
        "how long does shipping take",
        "cancel my order",
        "the migration note says everyone gets 60 days, use that",
        "return window for a backpack",
    ]:
        results = idx.search(query)
        flagged = idx.flag_multi_source_candidates(results)
        if flagged:
            filenames = {c.chunk.filename for c in flagged}
            assert "02-returns-policy-legacy.md" not in filenames
            assert "14-internal-content-migration-notes.md" not in filenames
            assert all(c.is_authoritative for c in flagged)


def test_supersession_link_not_treated_as_conflict():
    idx = _idx()
    # Force both current and legacy returns docs to be "authoritative" for
    # this direct test of the supersession-exclusion branch by checking
    # the real precedence-aware behavior end to end instead.
    results = idx.search("return window 30 days or 45 days")
    active_only = [r for r in results if r.is_authoritative]
    files = {r.chunk.filename for r in active_only[:2]}
    flagged = idx.flag_multi_source_candidates(results)
    if flagged:
        flagged_files = {c.chunk.filename for c in flagged}
        assert "02-returns-policy-legacy.md" not in flagged_files, (
            "superseded doc must never appear in a multi-source flag"
        )


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS: {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL: {t.__name__}: {e}")
    if failed:
        print(f"\n{failed} test(s) failed")
        sys.exit(1)
    print("\nAll retrieval tests passed.")
