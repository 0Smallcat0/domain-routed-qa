# Domain-routed question answering over PDFs

This system placed **5th in the IEEE CIS 2026 Technical Challenge on Domain-Specific Question Answering with LLMs**. It answers expert questions over a mixed collection of PDFs: documents of the IFMIF-DONES neutron source, AI research papers, and distractors. It runs offline on one GPU with a fixed language model, Olmo-3.1-32B-Instruct, and no fine-tuning.

The idea: **decide first which kind of question it is, from the evidence it retrieves and not only from its words.** A question can be about an accelerator facility without naming it. The documents it retrieves show it. Each kind then gets its own answer path, so one path can be improved without disturbing the other.

![Architecture](docs/architecture.svg)

| Result | |
|---|---|
| Final ranking | 5th, 6.79 of 10 points |
| Phase 1, private leaderboard | 64.58, 10th |
| Public leaderboard, best | 71.43 in 1,502 s (limit 3,600 s) |

The score is domain-balanced accuracy: the mean of the accuracies on facility and on paper questions. The final version was chosen on these same 50 public questions, so 71.43 is too high an estimate; the private leaderboard gave 64.58.

## How it works

1. **Index** (once per run). PyMuPDF reads the PDFs in parallel worker processes and rebuilds tables row by row. Passages of about 1,000 characters go into BM25 and a dense index (bge-base-en-v1.5).
2. **Route.** Six cues are combined: wording, facility names in the retrieved documents, the density of physics terms in the best document, and the votes of the eight best passages.
3. **Retrieve.** Ranks for the question and for a hypothetical answer (HyDE) are fused. The hypothetical answer weighs 0.7 on the facility path and 0.4 on the paper path.
4. **Grade.** The language model is asked whether a passage helps. Its probability of "Yes" is the relevance degree; passages below 0.1 are left out once ten others qualify.
5. **Answer.** The strongest document is placed next to the question. If the draft contains a calculation, a small calculator recomputes every step, and only a wrong or missing answer is written again.
6. **Finish.** A quoted source line is added without a model call, and a time governor cuts the work per question when the run falls behind.

## Run it

**Smoke test**: no GPU, no model weights, no internet and no challenge data. It runs the whole pipeline on three invented PDFs with a stand-in model.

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

For another domain, change the vocabulary in `dsqa/router.py` and the two prompts in `dsqa/prompts.py`. Then check the routing with `router_search/features.py`. All numbers are in `dsqa/config.py`.

## What each change did

The public leaderboard has 50 questions, and running the same file again gave the same score. The scores show that 15 questions are on the facility and 35 on papers, so `7 x facility + 3 x papers = 2.1 x score`, and the difference between two scores gives a net change in correct answers. Gains and losses inside it can cancel.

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

**Router thresholds.** All 112 settings of the two thresholds route 25 of the 25 sample questions of the starter kit correctly, so the thresholds need no search. The entry uses (1.0, 4), set by hand. The gap is wide: the best document has 2.56 to 9.02 physics terms per 1,000 characters for facility questions and 0.00 to 0.02 for paper questions. The genetic search in `router_search/` is there only as a check; it returns (1.0, 5) in its first generation.

## What is in here

```
submission/       main.py, build.sh and the package dsqa/
router_search/    a check of the two thresholds and the features it reads (numbers only)
tests/            smoke test with invented PDFs and a stand-in model
docs/             architecture figure and the script that draws it
```

The code is the final entry, reorganised for reading. The two answer paths were two near-copies of one file and are now one pipeline with two configurations; run-time logging was removed. With a stand-in model and a stand-in encoder, the original and this version gave identical prompts and answers on the 25 sample questions and in every mode of the time governor. This version has not been run on the challenge's servers.

**Not included:** the challenge's documents and questions. The organisers state that "the evaluation benchmark itself is never released". Sample questions are in their starter kit.

## Licence and citation

The code is under the [MIT licence](LICENSE). Libraries and models keep their own licences, listed in [THIRD_PARTY.md](THIRD_PARTY.md); note that PyMuPDF is AGPL-3.0. To cite this work, use [CITATION.cff](CITATION.cff).
