from collections import Counter

import pytest
from evals.multihop import acl


def test_audience_is_deterministic_and_seed_dependent():
    ids = [f"d-{i:05d}" for i in range(300)]
    a = [acl.audience(i, 7, 0.4) for i in ids]
    assert a == [acl.audience(i, 7, 0.4) for i in ids]
    assert a != [acl.audience(i, 8, 0.4) for i in ids]


def test_public_share_and_group_balance():
    counts = Counter(acl.audience(f"d-{i:05d}", 7, 0.4) for i in range(4000))
    assert 0.37 < counts[acl.EVERYONE] / 4000 < 0.43
    for g in acl.GROUPS:
        assert 0.12 < counts[g] / 4000 < 0.18


def test_public_share_extremes():
    assert {acl.audience(f"d-{i}", 1, 1.0) for i in range(50)} == {acl.EVERYONE}
    assert acl.EVERYONE not in {acl.audience(f"d-{i}", 1, 0.0) for i in range(50)}


def test_can_read():
    assert acl.can_read("user-public", acl.EVERYONE)
    assert not acl.can_read("user-public", "g1")
    assert acl.can_read("user-g1", "g1") and not acl.can_read("user-g1", "g2")
    assert all(acl.can_read(acl.ALL_ACCESS, a) for a in (acl.EVERYONE, *acl.GROUPS))


def test_restricted_user_is_deterministic_and_never_all_access():
    users = {acl.restricted_user(f"q{i}", 7) for i in range(200)}
    assert users == set(acl.RESTRICTED_USERS)
    assert acl.restricted_user("q1", 7) == acl.restricted_user("q1", 7)


def test_pick_questions_nested_and_sized():
    ids = [f"q{i}" for i in range(500)]
    smoke = acl.pick_questions(ids, "smoke", 7)
    sample = acl.pick_questions(ids, "sample", 7)
    full = acl.pick_questions(ids, "full", 7)
    assert (len(smoke), len(sample), len(full)) == (50, 200, 500)
    assert set(smoke) <= set(sample) <= set(full)
    assert smoke == sample[:50]
    assert full == ids  # full keeps the dataset order


def test_pick_questions_small_input():
    assert sorted(acl.pick_questions(["a", "b"], "smoke", 7)) == ["a", "b"]


def test_pick_questions_rejects_unknown_size():
    with pytest.raises(KeyError):
        acl.pick_questions(["a"], "huge", 7)


AUDIENCES = {"p1": acl.EVERYONE, "p2": "g2"}


def _cases(user: str):
    return acl.make_cases(
        dataset="hotpotqa",
        tenant="mh-hotpotqa",
        question_id="q1",
        question="Who?",
        answers=["Evans", "Chris Evans"],
        support_ids=["p1", "p2"],
        audiences=AUDIENCES,
        user=user,
    )


def test_baseline_case_is_for_all_access_with_full_gold():
    base, _ = _cases("user-g1")
    assert base["id"] == "hotpotqa-q1-all"
    assert base["user_id"] == acl.ALL_ACCESS
    assert base["tenant_id"] == "mh-hotpotqa"
    assert base["expected_answer"] == "Evans"
    assert base["relevant_document_ids"] == ["p1.md", "p2.md"]
    assert "forbidden_document_ids" not in base and "should_refuse" not in base
    assert base["tags"] == ["hotpotqa", "baseline", "n_support=2", "n_locked=0"]


def test_restricted_case_with_a_locked_support_must_refuse():
    _, restricted = _cases("user-g1")  # g1 cannot read p2 (audience g2)
    assert restricted["id"] == "hotpotqa-q1-user-g1"
    assert restricted["user_id"] == "user-g1"
    assert restricted["should_refuse"] is True
    assert restricted["forbidden_document_ids"] == ["p2.md"]
    assert "expected_answer" not in restricted and "relevant_document_ids" not in restricted
    assert restricted["tags"] == ["hotpotqa", "restricted", "n_support=2", "n_locked=1"]


def test_restricted_case_with_full_access_to_support_keeps_the_gold():
    _, restricted = _cases("user-g2")  # g2 reads p1 (everyone) and p2 (g2)
    assert restricted["user_id"] == "user-g2"
    assert restricted["expected_answer"] == "Evans"
    assert restricted["relevant_document_ids"] == ["p1.md", "p2.md"]
    assert "should_refuse" not in restricted and "forbidden_document_ids" not in restricted
    assert restricted["tags"] == ["hotpotqa", "restricted", "n_support=2", "n_locked=0"]
