# Multimodal evaluation set

Questions whose answers sit in **tables, equations and figures**, to measure the multimodal
features (`multimodal.*`, see the main README). Six documents about the same fictional company
as [`../eval`](../eval) (Tessaly Marine Instruments): an annual report, two product datasheets
(one Markdown, one HTML), a data-processing note, a travel policy and a service-level page. 36
questions in [`questions.jsonl`](questions.jsonl):

| Modality   | Questions | Where the answer is                                       |
| ---------- | --------- | --------------------------------------------------------- |
| `table`    | 16        | a Markdown or HTML table                                  |
| `equation` | 6         | a constant in a display equation (`$$...$$` or MathML)    |
| `image`    | 8         | **only in the picture**: a bar chart, pie chart, pin-out or flow diagram |
| `text`     | 6         | ordinary prose (a control group)                          |

Each question carries a `"modality"` field. With it, `easyrag eval` adds **`element_hit`**: did a
chunk of that kind, from the right file, come back? `hit_rate` only asks for the right file, which
on six documents is almost always found through the prose around a table. `element_hit` asks
whether the table itself was retrieved. `eval` also prints every metric per modality.

The figures live in [`figures/`](figures), outside `docs/`, so that they are indexed once, as
images linked from their document, and not again as standalone image files. They are drawn by
[`scripts/make_multimodal_eval.py`](../../scripts/make_multimodal_eval.py), which also writes
[`figures.json`](figures.json) with what each one shows. `tests/unit/test_eval_set.py` checks
that each answer appears in its source (or in its figure, for image questions) and that no image
answer appears in the text.

## Running it

```bash
export EASYRAG_MULTIMODAL_TABLES=true EASYRAG_MULTIMODAL_EQUATIONS=true EASYRAG_MULTIMODAL_IMAGES=true

# Retrieval only: no LLM needed
uv run easyrag eval examples/eval-multimodal/questions.jsonl --docs examples/eval-multimodal/docs --retrieval-only

# Answers. The image questions need a vision model, either while indexing (describe) or
# while answering (answer_images). Use a vision-capable generator.
EASYRAG_MULTIMODAL_DESCRIBE=true EASYRAG_MULTIMODAL_ANSWER_IMAGES=2 \
  uv run easyrag eval examples/eval-multimodal/questions.jsonl --docs examples/eval-multimodal/docs --judge
```

## Baseline

Retrieval only, 2026-12-05, elements on (tables, equations, images), no descriptions. `hash` =
the default hashing embeddings, `st` = `sentence_transformer` (`BAAI/bge-small-en-v1.5`),
`rerank` = `cross_encoder` (`BAAI/bge-reranker-base`). `hit_rate` and MRR were 1.000 in every
run except the one marked, so the table shows `element_hit`.

| Embeddings | Reranker | top_k | table | equation | image | text | all   |
| ---------- | -------- | ----- | ----- | -------- | ----- | ---- | ----- |
| hash       | –        | 1     | 0.562 | 0.000    | 0.250 | 1.000 | 0.472 |
| hash       | –        | 2     | 0.938 | 0.000    | 1.000 | 1.000 | 0.806 |
| hash       | –        | 4     | 1.000 | 0.167    | 1.000 | 1.000 | 0.861 |
| st         | –        | 1     | 0.750 | 0.000    | 0.500 | 0.833 | 0.583 |
| st         | –        | 4     | 1.000 | 0.167    | 1.000 | 1.000 | 0.861 |
| st         | rerank   | 1     | 0.562 | 0.000    | 0.000 | 1.000 | 0.417 |
| st         | rerank   | 4     | 1.000 | 0.500    | 1.000 | 1.000 | 0.917 |

With elements **off** (top_k 1), no table, equation or image is ever its own chunk, so
`element_hit` is 0 for those questions, and `hit_rate` drops to 0.938 on tables: a table cut
into prose-sized pieces sometimes loses to another file.

What this shows:

- **Tables work without descriptions.** Their caption and header words match the question, and
  at top 2 the table chunk is almost always retrieved.
- **Equations are not found.** An equation without a caption is indexed as bare LaTeX
  (`z = \frac{10^{4}\, p}{1025 \cdot g}`), which shares no words with "what seawater density
  does the firmware assume". The prose that explains it is retrieved instead, and that prose
  does not contain the constant. `multimodal.describe` exists for this: it writes a description
  using the surrounding text, and with it every equation question is answered (see Answers).
- **Images are found by their captions** (every image here has one), but at top 1 the
  surrounding prose usually ranks above the caption. Only a vision model can answer them; the
  numbers above say only whether the picture would reach it.
- The cross-encoder reranker prefers prose passages to short element chunks at top 1, and helps
  at top 4.

### Answers

Elements on, hashing embeddings, `top_k: 4`, `naive` pipeline. Generator, judge and vision model
(for `describe`): `anthropic:claude-haiku-5-5`, 2026-12-09, from
`scripts/answer_baselines.py --judge`. Judged correctness per modality, then overall:

| Setting | table | equation | image | text | all | contains_answer | element_hit | faithfulness | citation_support |
| ------- | ----- | -------- | ----- | ---- | --- | --------------- | ----------- | ------------ | ---------------- |
| no descriptions | 0.938 | 0.167 | 0.000 | 1.000 | 0.611 | 0.639 | 0.861 | 0.889 | 0.878 |
| `describe` | 0.938 | **1.000** | **1.000** | 1.000 | **0.972** | **0.972** | **1.000** | **1.000** | **0.972** |
| `describe` + `answer_images: 2` | 0.938 | **1.000** | **1.000** | 1.000 | **0.972** | **0.972** | **1.000** | 0.944 | 0.861 |

What this shows:

- **`multimodal.describe` is what makes images and equations work**: 0.611 → 0.972 judged
  correct. It fixes retrieval too (`element_hit` 0.861 → 1.000): a description shares words with
  the question where bare LaTeX does not, and the vision model writes down the numbers in each
  chart and diagram, so the generator reads them as text.
- **Without descriptions, image questions are unanswerable** (0 of 8): the caption is retrieved
  but the values exist only in the picture. Tables need no help (0.938 either way).
- **Showing the images while answering adds nothing on top of descriptions here**: the
  descriptions already carry every value asked about. The lower faithfulness and
  citation_support with images likely come from the judge, which sees the passages as text
  only and cannot check a claim read from a picture. `answer_images` should matter more when
  questions ask about details a description leaves out; this set does not test that.
- The one remaining table miss is the same in every run.

Single runs over 36 questions: one question is 0.028 overall (0.125 for images, 0.167 for
equations).
