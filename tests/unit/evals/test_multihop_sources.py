import pytest
from evals.multihop import sources

HOTPOT = {
    "_id": "h1",
    "question": "Who plays him?",
    "answer": "Evans",
    "supporting_facts": [["Newcomers", 0], ["Chris Evans", 1], ["Chris Evans", 2]],
    "context": [["Newcomers", ["a", "b"]], ["Chris Evans", ["c"]], ["Other", ["d"]]],
}
NQ = {
    "question": "oldest nba team",
    "reference": ["Sacramento Kings", "Knickerbockers"],
    "contexts": [
        {"title": "T1", "text": "x", "is_supporting": True},
        {"title": "T2", "text": "y", "is_supporting": False},
    ],
}
POPQA = {
    "id": 42,
    "question": "What is X's occupation?",
    "possible_answers": '["politician", "statesman"]',
    "paragraphs": [
        {"title": "X", "text": "t", "is_supporting": True},
        {"title": "Politician", "text": "u", "is_supporting": True},
        {"title": "Noise", "text": "v", "is_supporting": False},
    ],
}
MUSIQUE = {
    "id": "2hop__1_2",
    "question": "q",
    "answer": "Paris",
    "answer_aliases": ["Paree"],
    "answerable": True,
    "paragraphs": [
        {"idx": 0, "title": "A", "paragraph_text": "t", "is_supporting": True},
        {"idx": 1, "title": "B", "paragraph_text": "u", "is_supporting": False},
    ],
}


def test_hotpot_style_record():
    (q,) = sources.parse_questions([HOTPOT])
    assert q.id == "h1" and q.text == "Who plays him?" and q.answers == ["Evans"]
    assert q.support_titles == ["Newcomers", "Chris Evans"]  # unique, in order
    assert q.context_titles == ["Newcomers", "Chris Evans", "Other"]


def test_nq_record_uses_position_as_id_and_reference_as_answers():
    (q,) = sources.parse_questions([NQ])
    assert q.id == "0000"
    assert q.answers == ["Sacramento Kings", "Knickerbockers"]
    assert q.support_titles == ["T1"] and q.context_titles == ["T1", "T2"]


def test_popqa_record_decodes_the_answer_list():
    (q,) = sources.parse_questions([POPQA])
    assert q.id == "42"
    assert q.answers == ["politician", "statesman"]
    assert q.support_titles == ["X", "Politician"]


def test_musique_record_adds_aliases_and_skips_unanswerable():
    unanswerable = {**MUSIQUE, "id": "no", "answerable": False}
    qs = sources.parse_questions([MUSIQUE, unanswerable])
    assert [q.id for q in qs] == ["2hop__1_2"]
    assert qs[0].answers == ["Paris", "Paree"] and qs[0].support_titles == ["A"]
    assert qs[0].support_passages == [("A", "t")]


def test_support_passages_carry_the_text_when_the_record_has_it():
    popqa, hotpot = sources.parse_questions([POPQA, HOTPOT])
    assert popqa.support_passages == [("X", "t"), ("Politician", "u")]
    assert hotpot.support_passages == []  # sentences only, matched by title


def test_ids_are_filename_safe():
    (q,) = sources.parse_questions([{**HOTPOT, "_id": "a/b c"}])
    assert q.id == "a_b_c"


def test_unknown_record_shape_names_the_fields():
    with pytest.raises(ValueError, match="record fields: .*question"):
        sources.parse_questions([{"question": "q", "answer": "a"}])


def test_parse_corpus_ids_follow_position_and_ignore_idx():
    ps = sources.parse_corpus(
        "hotpotqa", [{"idx": 9, "title": "A", "text": "t"}, {"title": "B", "text": "u"}]
    )
    assert [p.id for p in ps] == ["hotpotqa-00000", "hotpotqa-00001"]
    assert ps[1].title == "B" and ps[1].text == "u"


def test_lfs_pointer_is_rejected_and_removed(tmp_path):
    f = tmp_path / "musique.json"
    f.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 12\n")
    with pytest.raises(RuntimeError, match="Git LFS pointer"):
        sources.check_not_lfs(f)
    assert not f.exists()


def test_real_json_passes_the_lfs_check(tmp_path):
    f = tmp_path / "ok.json"
    f.write_text('[{"title": "A", "text": "t"}]')
    sources.check_not_lfs(f)
    assert f.exists()


def test_dataset_keys():
    assert set(sources.DATASETS) == {"musique", "2wiki", "hotpotqa", "nq", "popqa"}
