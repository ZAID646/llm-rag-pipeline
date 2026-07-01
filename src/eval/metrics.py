from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall


class RAGEvaluator:
    def __init__(self):
        self.metrics = [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ]

    def evaluate(self, questions: list[str], answers: list[str], contexts: list[list[str]], ground_truth: list[str]) -> dict:
        data = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truth,
        }
        dataset = Dataset.from_dict(data)
        result = evaluate(dataset, metrics=self.metrics)
        return {k: round(v, 4) for k, v in result.items()}
