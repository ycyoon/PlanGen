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
python -m qa.qasper.run retrieval
python -m qa.retrieval.aggregate
python -m qa.retrieval.aggregate --check
python -m qa.retrieval.analysis
python -m qa.retrieval.bm25
python -m qa.qasper.short
python -m qa.qasper.short_analysis
```

## PopQA and paired fact changes

The cache stage encodes inputs for xRAG and ICAE. Training fits the reader adapters with a separate learning-rate search for each input condition. The final commands evaluate the paired bulletins, train the fixed-donor and Gaussian controls, and adapt readers to the bulletin task.

```bash
for stage in prepare cache train evaluate; do
    python -m qa.popqa.run "$stage" || exit 1
done
python -m qa.popqa.analysis
python -m qa.popqa.run facts
python -m qa.facts.analysis
python -m qa.jobs capacity
python -m qa.jobs adapt
```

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
python -m qa.jobs likelihood
python -m qa.xrag.likelihood.aggregate
```

## EntityQuestions

Run PopQA through evaluation first. The selection inputs combine the two datasets. Generation groups equal-length prompts and stops each answer separately. The default batch size is 64. BF16 decoding can vary with batch composition. Each inference receipt records single-question replays for eight controls.

```bash
python -m qa.selection.prepare
python -m qa.selection.features
python -m qa.selection.reader xrag
python -m qa.selection.reader icae
python -m qa.selection.data
base="$PLANGEN_QA/selection"
for arch in xrag icae; do
    n=2
    if [ "$arch" = icae ]; then n=3; fi
    for ((j=0; j<n; j++)); do
        python -m qa.selection.infer "$base/inputs/questions.jsonl" "$base/jobs/${arch}_$j" "$arch" --shard "$j" --shards "$n" || exit 1
    done
done
```

Use the PyTorch 2.11 environment for fitting. The paired comparison holds the actual fallback fixed while changing the score used to define training gains. The optional auxiliary-target comparison selects checkpoints under a timing constraint and depends on local hardware.

```bash
python -m qa.selection.fit xrag --shards 2
python -m qa.selection.fit icae --shards 3
python -m qa.selection.compare
python -m qa.selection.details
python -m qa.selection.auxiliary
```

See `selection/RESULTS.json` for the paired intervals and `selection/details.json` for the questions unique to each ranking. Outputs are under `$PLANGEN_QA`.

After completing the QASPER, xRAG and EntityQuestions workflows, run `python -m qa.selection.retrospective` to compare observed gain ranks with document scores and replay a half-budget allocation on the frozen readers. These diagnostics use known answers. Use `qa.selection.compare` for the held-out results from the learned predictors.
