# Compressed question answering

These commands prepare questions, train and compare readers, score generated answers, and test fixed-budget passage selection. Run them from the repository root on Linux. Use a fresh writable directory for each run. The CPU smoke test uses the bundled [fictional bulletins](../examples/README.md).

## Setup

Use Python 3.10 or 3.11 and a PyTorch build for your hardware. Install PyTorch 2.5.1 for the original xRAG and QASPER runs, including the likelihood check. Use a separate environment with PyTorch 2.11.0 for PopQA adaptation and the small ranking networks. The non-adapted reader generation used PyTorch 2.5.1. Use the same absolute output path in both environments.

```bash
python -m pip install -r qa/requirements.txt
python -m qa.smoke
export PLANGEN_QA="$PWD/runs/qa"
mkdir -p "$PLANGEN_QA"/{assets/raw,assets/models,external}
```

Look for `QA_SMOKE_PASS`. Full training and generation need a CUDA device with BF16 support, space for the model files, per-question representations and checkpoints, and access to the upstream datasets and weights. Run only the workflows you need. Keep the input and code files fixed throughout a run. If a stage fails, examine its log before reusing any existing output. Use a new run directory to repeat an experiment.

## Upstream inputs

Place these source checkouts under `$PLANGEN_QA/external`. Install the model snapshots under `$PLANGEN_QA/assets/models` using the listed directory names. Follow each provider's access and license terms.

| Upstream | Local directory | Revision |
| --- | --- | --- |
| [xRAG](https://github.com/Hannibal046/xRAG) including evaluation data | `external/xRAG` | `121fa4180a8c1fa0ec1af5901d879452e5c9ce89` |
| [ICAE](https://github.com/getao/icae) | `external/icae` | `469a46886a92dd5e76b2d12a8bac0fb7ed7d4cdd` |
| [xRAG 7B](https://huggingface.co/Hannibal046/xrag-7b) | `assets/models/Hannibal046--xrag-7b` | `3767571cc0d58b5babc8eac0f3ea0f269cfa27ec` |
| [SFR](https://huggingface.co/Salesforce/SFR-Embedding-Mistral) | `assets/models/Salesforce--SFR-Embedding-Mistral` | `33a60fe7b5e00b9414981280c571e8a4f9f42f1b` |
| [Mistral](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) | `assets/models/mistral-7b-instruct-v0.2` | `63a8b081895390a26e140280378bc85ec8bce07a` |
| [ICAE QA weights](https://huggingface.co/sggetao/icae) | `assets/models/icae-qa/mistral_7b_ft_icae.safetensors` | `c95c70d670c8a284550610b49b0f26d2a3b2d1e3` |

Save the required files under `$PLANGEN_QA/assets/raw`. Keep compressed archives intact.

- QASPER uses [qasper-train-dev-v0.3.tgz](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz) and [qasper-test-and-evaluator-v0.3.tgz](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz).
- PopQA uses [popqa.json](https://raw.githubusercontent.com/Trustworthy-Information-Access/Passage-Injection/main/datasets/popqa.json), [popQA.tsv](https://raw.githubusercontent.com/AlexTMallen/adaptive-retrieval/main/data/popQA.tsv) and [psgs_w100.tsv.gz](https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz).
- TriviaQA uses the xRAG checkout. NQ-open and WebQuestions use the same Wikipedia archive as PopQA, [nq-test.tar.gz](https://www.dropbox.com/s/c7ooi5fgy658cri/nq-test.tar.gz?dl=1) and [webq-test.tar.gz](https://www.dropbox.com/s/n8v2o00231e9lkl/webq-test.tar.gz?dl=1).
- EntityQuestions uses [development.pkl](https://osf.io/download/66aa191e8a23b3b2b4933dbb/) and [confirmation.pkl](https://osf.io/download/rm2bd/). Preparation verifies the archive hashes and uses [fixed indices](selection/excluded_indices.json) to exclude questions seen in earlier QA datasets.

## QASPER

Run evidence-based projector training before retrieval. The retrieval workflow evaluates TF-IDF and dense retrieval. The BM25 command checks evidence coverage only.

```bash
python -m qa.qasper.run evidence
python -m qa.qasper.aggregate
python -m qa.qasper.aggregate --check
python -m qa.qasper.decoder train
python -m qa.qasper.decoder summarize
python -m qa.qasper.run retrieval
python -m qa.retrieval.aggregate
python -m qa.retrieval.aggregate --check
python -m qa.retrieval.analysis
python -m qa.retrieval.bm25
python -m qa.qasper.short
python -m qa.qasper.short_analysis
```

The decoder run uses the QASPER evidence cache. It fixes the encoder and projector, then adapts decoder LoRA weights separately with the correct passage vector, a vector from another paper, the question alone, or evidence text. The first two receive the correct evidence vector at evaluation. Each arm screens three rates over 128 updates, then fits ten orders over 512 updates. See `qasper_decoder/summary.json`.

To compare learning-rate selection by validation loss and generated answer F1, run the following after the QASPER stages above. Use PyTorch 2.5.1. The expanded screen selects a second rate for each input. Both sets of fits use the same data order within each seed. Checkpoint selection within each fit uses validation loss. The F1 rule selects a single rate per input by averaging over all 667 development questions and ten seeds, breaking ties in favor of the smaller rate. The test command reuses identical fits across rules.

```bash
for stage in screen fit development select test; do
    python -m qa.qasper.matched "$stage" || exit 1
done
python -m qa.qasper.matched_analysis expanded
python -m qa.qasper.matched_analysis f1
```

The two summaries in `qasper_matched/{expanded,f1}_results.json` include both prompt styles, evidence strata, simultaneous intervals and retrospective assignments. Use `qasper_matched/SELECTED.json` to inspect the per-input choices.

## PopQA and paired fact changes

The cache stage encodes inputs for xRAG and ICAE. Training fits the reader adapters with a separate learning-rate search for each input condition. The final commands evaluate the paired bulletins, train the fixed-donor and Gaussian controls, and adapt readers to the bulletin task.

```bash
for stage in prepare cache train evaluate; do
    python -m qa.popqa.run "$stage" || exit 1
done
python -m qa.popqa.analysis
python -m qa.popqa.contrasts
python -m qa.popqa.run facts
python -m qa.facts.analysis
python -m qa.jobs capacity
python -m qa.jobs adapt
```

Use `popqa/paired_f1.json` for the final F1 comparisons. The `reader` and `intervention` sections each adjust for six contrasts across two readers (12 per family). The reader family includes the full-text gap. All conditions share 20,000 paired draws of five seeds and question components. The four `retention_percent` intervals recompute the numerator and denominator together on each draw. The separate `qa.popqa.analysis` summaries adjust eight comparisons per architecture across F1 and NLL and serve a different purpose.

Run the following after the PopQA and bulletin runs. The subgroup analysis checks for answer aliases in the input and estimates paired gains separately for questions with and without a match. The cross-question run queries both people in both bulletin versions. It also evaluates short bulletins and the first PopQA passage (up to 180 tokens) with the existing xRAG readers. Keep the same output path so the cache and checkpoint references resolve.

```bash
python -m qa.popqa.subgroups
for stage in prepare encode evaluate; do
    python -m qa.facts.cross "$stage" || exit 1
done
python -m qa.facts.cross_analysis
```

See `alias_coverage.json` and `cross/summary.json` for the results.

## Public xRAG

The control runs compare retrieved passages, alternative passages, shuffled inputs, random strings, zero vectors and omitted passages. Generate the controls before the prompt comparison, which reuses the random-string representations. The batch-of-four and likelihood checks use the same cached vectors.

```bash
python -m qa.xrag.prepare
python -m qa.jobs cache
python -m qa.jobs controls
python -m qa.xrag.analysis
python -m qa.xrag.prefix
python -m qa.jobs native
python -m qa.xrag.prompts
python -m qa.jobs batch4
python -m qa.xrag.likelihood.prepare
python -m qa.xrag.native_scores
python -m qa.xrag.factorial stage
python -m qa.xrag.factorial run
python -m qa.xrag.factorial_scores
python -m qa.xrag.stopping_intervals
python -m qa.jobs likelihood
python -m qa.xrag.likelihood.aggregate
```

The prompt and donor summaries retain raw results alongside scores excluding special tokens. The joint stopping check runs on 512 deterministic questions per benchmark. It scores both the punctuation prefix and the EOS continuation of the same single-question trajectory. Batches of four use a separate generation call. Repeat `qa.xrag.factorial run` on separate GPUs sharing the output directory to divide blocks. Run `qa.xrag.factorial_scores` once all 48 blocks complete. See `stopping/cells.csv` for all 90 conditions. Replaying batch decoding with another software version can change outputs.

See `stopping/MATCH_INTERVALS.json` for the paired Match differences. Components link questions through shared retrieval IDs and batches of four. Each of 50,000 draws uses the same components across inputs and both instructions. The 36 input gains and 12 differences between stopping rules have separate Bonferroni adjustments. A positive attenuation means the gain fell when generation continued beyond punctuation.

The likelihood worker tokenizes the complete prompt, one space and the first stripped official alias together. It checks that the prompt is an unchanged prefix and that all ten inputs use identical answer IDs. Previously, separately encoding the answer could introduce an extra space token. Keep prior runs intact and use a fresh run directory for joint tokenization. In `likelihood/RESULTS.json`, `primary` gives four paired NLL contrasts, averaging datasets equally. In `position_contrasts`, the first-token and later-token contributions each use the total number of answer tokens as divisor. They sum to the primary contrast up to floating point error. Raw first-token NLL and later-token NLL on multi-token answers are also available.

## EntityQuestions

Run PopQA through evaluation first. Use the same absolute output directory for the reader runs and predictor fitting.

```bash
python -m qa.selection.prepare
python -m qa.selection.features
python -m qa.selection.reader xrag
python -m qa.selection.reader icae
python -m qa.selection.data
python -m qa.selection.extra
```

The extra inputs pair the document reader's Match with the reference reader's Match. `selection/pageviews.json` contains the maximum October 2022 English Wikipedia page views among linked question entities, in the fixed evaluation order. Null denotes missing counts. The popularity rule prioritizes missing counts and then low counts, keeping input order for ties.

Use the PyTorch 2.5.1 environment to generate the two unadapted answers independently for each question. Each architecture and shard can run on a different GPU.

```bash
for arch in xrag icae; do
    for j in $(seq 0 31); do
        python -m qa.selection.single "$arch" "$j" || exit 1
    done
done
```

Use the PyTorch 2.11 environment for the predictors. All labels are evaluated by the same answer F1 with the trained question-only fallback. The retrospective command also needs the QASPER and TriviaQA outputs.

```bash
for arch in xrag icae; do
    python -m qa.selection.fit "$arch" --single || exit 1
done
python -m qa.selection.policy
python -m qa.selection.retrospective --single
```

See `selection/POLICY.json` for paired intervals, reference policies and selection overlap. Each `single_predictions` subdirectory contains the fitted weights, a score file, bootstrap draws and `curves.npz` with F1 at every passage count. `selection/frozen_hindsight.json` uses known answers. The optional `python -m qa.selection.auxiliary` comparison fits two output scores with and without a shared-vector target and depends on local timing.
