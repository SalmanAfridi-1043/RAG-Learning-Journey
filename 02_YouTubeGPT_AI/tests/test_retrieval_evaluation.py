from app.services.retrieval_service import retrieve_chunks

VIDEO_ID = "rtETLWJMgMU"
TOP_K = 2

THRESHOLD_VALUES = [1.15, 1.18, 1.20, 1.25, 1.35, 1.50, 1.70]

EVALUATION_QUESTIONS = {
    "RELEVANT": [
        "Who is Frank in the transcript?",
        "What did Frank say about bravery?",
    ],
    "PARTIALLY_RELEVANT": [
        "What happens in the next Spider-Man movie?",
    ],
    "IRRELEVANT": [
        "What is the capital of France?",
    ],
}


def run_threshold_test():
    print("\nYOUTUBE GPT - THRESHOLD CALIBRATION")
    print(f"VIDEO ID: {VIDEO_ID}")
    print(f"TOP-K: {TOP_K}")

    for threshold in THRESHOLD_VALUES:
        print("\n" + "=" * 75)
        print(f"MAX DISTANCE: {threshold}")
        print("=" * 75)

        for category, questions in EVALUATION_QUESTIONS.items():
            for question in questions:
                results = retrieve_chunks(
                    query=question,
                    top_k=TOP_K,
                    max_distance=threshold,
                    video_id=VIDEO_ID,
                )

                print(f"\n[{category}] {question}")
                print(f"Chunks accepted: {len(results)}")

                for result in results:
                    print(f"  ID: {result['id']} | Distance: {result['distance']:.4f}")


if __name__ == "__main__":
    run_threshold_test()
