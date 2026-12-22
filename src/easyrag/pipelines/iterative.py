from __future__ import annotations

from typing import Any

from easyrag.config import Config
from easyrag.pipelines.base import BasePipeline
from easyrag.prompts import ITERATIVE_QUERY_TEMPLATE, build_rag_prompt
from easyrag.schema import RAGResponse, RetrievedChunk


class IterativeRAGPipeline(BasePipeline):
    """Iterative retrieval-generation (ITER-RETGEN, Shao et al., 2023; FlashRAG IterativePipeline).

    Each round retrieves with the question plus the previous answer, so facts surfaced in one round
    pull in the passages needed for the next. Helps on multi-hop questions.

    At most `max_iterations` rounds: it stops early, without writing another answer, once a round
    finds the same passages as the one before, as the model has already answered from those.
    """

    retrieval_needs_generation = True

    def __init__(self, *args: Any, max_iterations: int = 3, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_iterations = max(1, max_iterations)

    @classmethod
    def config_kwargs(cls, config: Config) -> dict[str, Any]:
        return {"max_iterations": config.pipeline.max_iterations}

    def run(self, question: str) -> RAGResponse:
        answer = ""
        contexts: list[RetrievedChunk] = []
        history: list[dict[str, str]] = []
        for _ in range(self.max_iterations):
            query = (
                ITERATIVE_QUERY_TEMPLATE.format(question=question, previous_answer=answer)
                if answer
                else question
            )
            found = self.retrieve(query, question)
            # Any order: the longer query often only reorders them. The answer's [n] citations
            # follow the order it was written from, so keep those contexts.
            if history and _passages(found) == _passages(contexts):
                break
            contexts = found
            prompt = build_rag_prompt(question, contexts, self.prompt_template)
            answer = self.generate_answer(prompt, contexts)
            history.append({"query": query, "answer": answer})
        return RAGResponse(
            question=question, answer=answer, contexts=contexts, metadata={"iterations": history}
        )


def _passages(results: list[RetrievedChunk]) -> set[tuple[str, str]]:
    return {(r.chunk.id, r.chunk.content) for r in results}  # content: a compressor may trim it
