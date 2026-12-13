from evaluation.evaluate_retrieval import relevant_passage_rank


def test_retrieval_evaluation_requires_the_expected_passage_not_just_paper_title():
    row = {"expected_title_contains": "attention is all you need",
           "expected_terms": ["multi-head self-attention", "feed-forward"]}
    results = [
        {"metadata": {"title": "Attention Is All You Need"},
         "text": "This chunk discusses BLEU scores and machine translation."},
        {"metadata": {"title": "Attention Is All You Need"},
         "text": "Each encoder layer uses multi-head self-attention."},
        {"metadata": {"title": "Attention Is All You Need"},
         "text": "The second sublayer is a feed-forward network."},
    ]

    assert relevant_passage_rank(results, row) == 3


def test_retrieval_evaluation_reports_miss_when_only_paper_title_matches():
    row = {"expected_title_contains": "attention is all you need",
           "expected_terms": ["multi-head self-attention", "feed-forward"]}
    results = [{"metadata": {"title": "Attention Is All You Need"},
                "text": "A different passage from the right paper."}]

    assert relevant_passage_rank(results, row) is None
