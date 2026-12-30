from ragstack.application.evaluation import EvalRunner
from ragstack.domain.models import Answer, EvalCase, Trace


class Result:
    def __init__(self, refused):
        self.answer, self.evidence, self.trace = Answer(text="", refused=refused), [], Trace(question="q")


async def run(refused, *should_refuse):
    async def ask(tenant, user, question):
        return Result(refused)

    cases = [
        EvalCase(id=str(i), question="q", user_id="u", should_refuse=s, tags=[f"t{i}"])
        for i, s in enumerate(should_refuse)
    ]
    return await EvalRunner(lambda: ask).run("c", {}, cases)


async def test_a_case_without_a_refusal_verdict_is_not_scored():
    result = await run(True, True, False, None)
    assert [r["refusal_correct"] for r in result.per_case] == [1.0, 0.0, None]
    assert result.metrics["refusal_correct"] == 0.5


async def test_rows_keep_the_tags_of_their_case():
    assert [r["tags"] for r in (await run(False, False, False)).per_case] == [["t0"], ["t1"]]
