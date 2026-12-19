from plangen.easy_source import build_easy_records
from plangen.evaluate import evaluate_suite, train_models
from plangen.ranking import gold_at_one


def test_easy_evaluator_emits_paper_metrics():
    rows = build_easy_records(32, 1, blocks_per_doc=8, block_size=8)
    train, test = rows[:24], rows[24:]
    result = evaluate_suite(train, test, "block_hidden", 1)
    assert "local_window" in result["nll"]
    assert "plangen" in result["nll"]
    assert "local_minus_plangen" in result["nll"]
    assert all(k in result["interventions"] for k in ["swap", "scramble", "dropout", "boundary_shift"])
    models = train_models(train, "block_hidden")
    ranking = gold_at_one(models["local_window"], models["plangen"], test)
    assert "gold_at_1_local" in ranking
    assert "gold_at_1_plangen" in ranking
