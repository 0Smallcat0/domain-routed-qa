# Domain-routed question answering over PDFs

This system placed **5th in the IEEE CIS 2026 Technical Challenge on Domain-Specific Question Answering with LLMs**. It answers expert questions over a mixed collection of PDFs: documents of the IFMIF-DONES neutron source, AI research papers, and distractors. It runs offline on one GPU with a fixed language model, Olmo-3.1-32B-Instruct, and no fine-tuning.

The idea: **decide first which kind of question it is, from its words and from the documents it retrieves.** A question can be about an accelerator facility without naming it. The documents it retrieves show it. Each kind then gets its own answer path, so one path can be changed without changing the other.

![Architecture](docs/architecture.svg)

| Result | |
|---|---|
| Final ranking | 5th, 6.79 of 10 points |
| Phase 1, private leaderboard | 64.58, 10th |
| Public leaderboard, best | 71.43 in 1,502 s (limit 3,600 s) |

The score is domain-balanced accuracy: the mean of the accuracies on facility and on paper questions. The final version was chosen on these same 50 public questions, so 71.43 is too high an estimate; the private leaderboard gave 64.58.

## How it works

1. **Index** (once per run). PyMuPDF reads the PDFs in parallel worker processes. On pages that name a table, tables become rows of text; no new page is started after 8 s per PDF. Pages without a text layer are skipped (no OCR). Passages, filled until they hold at least 1,000 characters, go into BM25 and a dense index (bge-base-en-v1.5).
2. **Route.** Rules are tried in turn, and the first that fires sends the question to the facility path: facility names or physics terms in the question, facility names in the retrieved documents, the density of physics terms in the best document, and the votes of the eight best passages. One term such as `fusion` or `accelerator` is enough, so an AI question about "multimodal fusion" takes the facility path. If nothing fires, the language model names the field in one word; when the run is behind schedule, the question goes to the paper path without this check.
3. **Retrieve.** Ranks for the question and for a hypothetical answer (HyDE) are fused. The hypothetical answer weighs 0.7 on the facility path and 0.4 on the paper path.
4. **Grade.** The language model is asked whether a passage helps. It reads the first 1,300 characters; its probability of "Yes" is the relevance degree; passages below 0.1 are left out once ten others qualify.
5. **Answer.** The strongest document is placed next to the question. While on schedule, a draft that opens by declining is asked again. If it states a result with `=` or `≈`, the model lists its calculations, a small calculator recomputes the lines it can read, and a result outside the tolerance (1 % on the facility path, the written digits on the paper path) causes one rewrite, which is not checked again. A result about 100, 1,000 or 1,000,000 times too large or too small (within 0.5 %) is taken as a change of unit and passes.
6. **Finish.** A quoted source line is added when a sentence of the documents qualifies, without a model call, and a time governor cuts the work per question when the run falls behind.

## Run it

**Smoke test**: no GPU, no model weights, no internet and no challenge data. It runs the pipeline without the dense index on three invented PDFs with a stand-in model. Python 3.10 to 3.13.

```
pip install -r requirements.txt
python tests/test_smoke.py
python router_search/search.py
```

**Build a submission.** `submission/` has the layout of the organisers' [starter kit](https://github.com/jucls/IEEE-CIS-DSQA-Starter-Kit): `main.py` with `answer(question, corpus_dir, model_id)`, and a `build.sh` that makes the zip.

```
cd submission && bash build.sh      # fetches the encoder, writes ../submission.zip
```

**Ask your own PDFs.** This needs a CUDA GPU that holds the model in bfloat16, about 64 GB for the weights.

```
cd submission
python -c "import main; print(main.answer('Your question?', '/path/to/pdfs', 'allenai/Olmo-3.1-32B-Instruct'))"
```

An empty answer means that something failed on the way, for example that the model did not load; set the environment variable `DSQA_DEBUG=1` to see the message.

For another domain, change the word lists in `dsqa/router.py` (and `GENERIC_NAMES` in `dsqa/retrieval.py`) and the domain texts in `dsqa/prompts.py`, including the prompts for the hypothetical answer and the router's model check. `router_search/features.py` writes what the router sees for your corpus and labelled questions, without tables; compare it with your labels. Most budgets are in `dsqa/config.py`; other constants sit beside the code that uses them.

## What each change did

The public leaderboard has 50 questions, and running the same file again gave the same score. The scores fit 15 questions on one domain and 35 on the other; we read the 15 as the facility from diagnostic submissions, so `7 x facility + 3 x papers = 2.1 x score`, and if a change affects only one domain, the difference between two scores gives its net change in correct answers. Gains and losses inside it can cancel. The score alone does not fix the counts (67.14 is 12 and 19, but also 9 and 26): the 12 / 19 of v3 rests on a diagnostic submission, and the rows below it on changes to the paper path only. The leaderboard reports none of these counts.

| Version | Score | Facility / papers correct | Time (s) |
|---|---|---|---|
| Hybrid retrieval, graded relevance, time governor | 61.43 | | 932 |
| + tables, hypothetical answer, larger context | 63.81 | | 1,431 |
| + calculator check and revision (v3) | 67.14 | 12 / 19 | 1,482 |
| + **two paths**, new paper path | 68.57 | 12 / 20 | 1,512 |
| + hypothetical-answer weight 0.7 -> 0.4 on papers | 70.00 | 12 / 21 | 1,483 |
| + 56 instead of 40 passages graded on papers | 71.43 | 12 / 22 | 1,511 |
| + quoted source line (**final entry**) | **71.43** | 12 / 22 | 1,502 |

Tried and not kept:

| Change | Score | Compared with |
|---|---|---|
| Three sampled answers, the model picks one | 65.71, twice the time | 67.14 |
| Reason first, then answer | 63.81 | 67.14 |
| Style prompt on the paper path | 64.29 | 67.14 |
| Hypothetical-answer weight 1.0 on papers | 67.14 | 68.57 |
| Hypothetical-answer weight 0.2 on papers | 67.14 | 70.00 |
| 72 instead of 56 passages graded on the facility path | 66.67 | 70.00 |

**Router thresholds.** On the 25 sample questions of the starter kit, all 112 settings of the two thresholds give the same result: the rules send all 10 facility questions to the facility path and fire on none of the 15 paper questions. In a run those 15 go to the model's one-word check, which this test does not include. On this sample the two thresholds decide nothing: the wording of the question or a facility name in the best document already settles all 10 facility questions. So the sample cannot tell the settings apart; (1.0, 4) was set by hand. The gap is wide: the best document has 2.56 to 9.02 physics terms per 1,000 characters for facility questions and 0.00 to 0.02 for paper questions.

## What is in here

```
submission/       main.py, build.sh and the package dsqa/
router_search/    a check of all threshold settings and the features it reads (numbers only)
tests/            smoke test with invented PDFs and a stand-in model
docs/             architecture figure and the script that draws it
```

The code is the final entry, reorganised for reading. The two answer paths were two near-copies of one file and are now one pipeline with two configurations; run-time logging was removed. With a stand-in model and a stand-in encoder, the original and this version gave identical prompts and answers on the 25 sample questions and in every mode of the time governor. This version has not been run on the challenge's servers.

**Not included:** the challenge's documents and questions. The organisers state that "the evaluation benchmark itself is never released". Sample questions are in their starter kit.

## Licence and citation

The code is under the [MIT licence](LICENSE). Libraries and models keep their own licences, listed in [THIRD_PARTY.md](THIRD_PARTY.md); note that PyMuPDF is AGPL-3.0. To cite this work, use [CITATION.cff](CITATION.cff).
