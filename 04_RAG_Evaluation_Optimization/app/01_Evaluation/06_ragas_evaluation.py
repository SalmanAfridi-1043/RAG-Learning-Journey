from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextRecall,
    FactualCorrectness,
)

from app.core.llm import primary_model


model = primary_model

# 1. Evaluation Dataset
evaluation_data = [
    {
        "user_input": "What are the benefits of RAG?",
        "retrieved_contexts": [
            (
                "RAG reduces hallucinations by providing "
                "relevant external information to LLMs."
            ),
            ("RAG allows language models to access updated external knowledge."),
        ],
        "response": (
            "RAG reduces hallucinations using external "
            "information and allows LLMs to access "
            "updated knowledge."
        ),
        "reference": (
            "RAG reduces hallucinations by providing "
            "external information and allows LLMs "
            "to access updated knowledge."
        ),
    },
    {
        "user_input": "What is ChromaDB?",
        "retrieved_contexts": [
            (
                "ChromaDB is an open-source vector database "
                "used to store and retrieve embeddings."
            ),
        ],
        "response": (
            "ChromaDB is an open-source vector database "
            "used for storing and searching embeddings."
        ),
        "reference": (
            "ChromaDB is an open-source vector database "
            "that stores and retrieves embeddings."
        ),
    },
]


# 2. Create RAGAS Evaluation Dataset
def create_evaluation_dataset():

    # Converts our Python evaluation records into a RAGAS-compatible dataset.
    dataset = EvaluationDataset.from_list(evaluation_data)

    return dataset


# 3. Run RAGAS Evaluation
def run_ragas_evaluation():

    # Wrap our existing centralized LLM
    # Connects our existing LangChain LLM to RAGAS.
    evaluator_llm = LangchainLLMWrapper(model)

    # Create evaluation dataset
    dataset = create_evaluation_dataset()

    # Define RAGAS Metrics|RAGAS already provides these evaluation implementations.
    metrics = [
        Faithfulness(),
        LLMContextRecall(),
        FactualCorrectness(),
    ]

    print("\nStarting RAGAS Evaluation...")

    # Evaluate Dataset
    # evaluate() - Runs the evaluation against the complete dataset and returns the results.
    results = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
    )

    # Display Results
    print("\n" + "=" * 55)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 55)

    print(results)

    # Display Individual Results
    print("\nIndividual Evaluation Results:")

    print(results.to_pandas().to_string(index=False))


# 4. Main Execution
if __name__ == "__main__":
    run_ragas_evaluation()


# RAGAS (Retrieval-Augmented Generation Assessment) is an open-source framework designed to evaluate RAG applications.

# Instead of manually writing evaluation logic for every metric, RAGAS provides ready-made evaluation metrics.

# RAGAS makes it easier to evaluate the RAG quality and performance. It provides builtin classes and matrics to make it super easy


# Important RAGAS metrics:
# Metric                    What it evaluates
# Faithfulness              Is the answer supported by context?
# Answer Relevancy          Does the answer address the question?
# Context Precision	        Are relevant contexts ranked higher?
# Context Recall	        Does the retrieved context cover the reference answer?
