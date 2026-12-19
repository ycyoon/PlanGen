# Synthetic examples

[Preview a bulletin pair, two color prompts and a story excerpt](preview.json).
The names, assignments and stories are fictional. Each archive contains UTF-8 JSON Lines with one record per line.

| File | Records | How to use it |
| --- | ---: | --- |
| [Fictional bulletins](fictional_bulletins.jsonl.gz) | 2,688 | Group by `split` and `pair`. Two versions answer the same question after two names exchange colors. |
| [Color prediction](color_prediction.jsonl.gz) | 5,152 | Group by `split` and `group`. Each group contains four verified colors and one shared recent clue. |
| [Stories](stories.jsonl.gz) | 14,400 | Each story has six labels pointing to where a value is assigned and where it is used later. |
| [Story target index](story_targets.jsonl.gz) | 18,116 | Join `story_id` and `label_id` to a story and its label's `id`. Filter by `series` and `split` before scoring. |

## Read a story

Run this from the repository root with Python 3.

```python
import gzip
import json

with gzip.open("examples/stories.jsonl.gz", "rt", encoding="utf-8") as f:
    story = json.loads(next(f))
label = story["labels"][0]
prompt = story["text"][:label["target_start"]]
print(prompt[-150:])
print(label["answer"])
```

Use only the text before `target_start` as the prompt. Both `source_start` and `target_start` are zero-based character offsets. Each `story_id` includes a pool name because different pools can reuse a document number. The index records selected targets and preserves their original order within a series and split. Some series share stories. A label gives the full value, even when an experiment scored only one token.

## Read a color example

The bulletin splits contain 1,024 training, 64 development and 256 confirmation pairs. Use `context` and `question` as input. The `answer` belongs to this version and `alternative` to the paired version. Each `context_ids` array contains the original 1,024 Mistral-7B-Instruct-v0.2 token IDs.

The prediction splits contain 1,024 training, 64 development and 200 confirmation groups. Use `prompt` as input. The early record determines the answer. For weighted accuracy, use weight 12 for the matching clue and 1 for each mismatch. The original 768 Llama-3.2-3B input IDs are in `input_ids`. The next token is `answer_id`.
