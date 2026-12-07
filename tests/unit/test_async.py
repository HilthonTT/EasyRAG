"""`arun`, `abatch` and `astream`: the pipeline from an event loop."""

import asyncio

import pytest

from easyrag import Config, Document, NaiveRAGPipeline


def _pipeline(sample_documents: list[Document]) -> NaiveRAGPipeline:
    pipeline = NaiveRAGPipeline.from_config(Config())
    pipeline.index(sample_documents)
    return pipeline


def test_arun_matches_run(sample_documents: list[Document]) -> None:
    pipeline = _pipeline(sample_documents)
    question = "What is the capital of France?"
    response = asyncio.run(pipeline.arun(question))
    assert response.answer == pipeline.run(question).answer
    assert response.contexts[0].chunk.source == "france.txt"


def test_abatch_keeps_the_order(sample_documents: list[Document]) -> None:
    pipeline = _pipeline(sample_documents)
    questions = ["capital of France?", "capital of Germany?", "programming language?"]
    responses = asyncio.run(pipeline.abatch(questions, concurrency=2))
    assert [r.answer for r in responses] == [pipeline.run(q).answer for q in questions]


def test_astream_yields_the_answer(sample_documents: list[Document]) -> None:
    pipeline = _pipeline(sample_documents)
    question = "What is the capital of France?"

    async def collect() -> tuple[int, str]:
        contexts, pieces = await pipeline.astream(question)
        return len(contexts), "".join([piece async for piece in pieces])

    n_contexts, answer = asyncio.run(collect())
    assert n_contexts > 0
    assert answer == pipeline.run(question).answer


def test_abatch_rejects_zero_concurrency(sample_documents: list[Document]) -> None:
    pipeline = _pipeline(sample_documents)
    with pytest.raises(ValueError, match="concurrency"):
        asyncio.run(pipeline.abatch(["q"], concurrency=0))
