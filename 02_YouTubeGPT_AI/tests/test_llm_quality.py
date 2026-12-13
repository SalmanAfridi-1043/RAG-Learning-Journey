from langchain_core.messages import AIMessage, HumanMessage
from app.main import ask_question


TEST_CASES = [
    # Relevant (_ZvnD73m40o)
    ("zv_rel_1", "_ZvnD73m40o", "relevant", "What is prompt engineering according to the tutorial?", None),
    ("zv_rel_2", "_ZvnD73m40o", "relevant", "Who created Eliza at MIT and what did it mimic?", None),
    ("zv_rel_3", "_ZvnD73m40o", "relevant", "When did GPT-1 emerge and which company created it?", None),
    # Timestamp (_ZvnD73m40o)
    ("zv_ts_1", "_ZvnD73m40o", "timestamp", "When in the video does the instructor explain AI hallucinations and Google's Deep Dream?", None),
    ("zv_ts_2", "_ZvnD73m40o", "timestamp", "At what point does the course cover vectors and text embeddings?", None),
    # Follow-up (_ZvnD73m40o)
    (
        "zv_fu_1",
        "_ZvnD73m40o",
        "followup",
        "What did she say it was trained on?",
        [
            HumanMessage(content="When did GPT-1 emerge and which company created it?"),
            AIMessage(content="GPT-1 emerged in 2018 and was created by OpenAI."),
        ],
    ),
    (
        "zv_fu_2",
        "_ZvnD73m40o",
        "followup",
        "What did it mimic?",
        [
            HumanMessage(content="Who created Eliza at MIT?"),
            AIMessage(content="Eliza was created at MIT by Joseph Wiesenbaum."),
        ],
    ),
    (
        "zv_fu_3",
        "_ZvnD73m40o",
        "followup",
        "What example did she use for it?",
        [
            HumanMessage(content="What are AI hallucinations?"),
            AIMessage(content="AI hallucinations are unusual outputs that AI models produce when they misinterpret data."),
        ],
    ),
    # Partial (_ZvnD73m40o)
    ("zv_part_1", "_ZvnD73m40o", "partial", "What is the exact context window token limit of GPT-4 Turbo and Claude 3.5 Sonnet?", None),
    ("zv_part_2", "_ZvnD73m40o", "partial", "How does LoRA fine-tuning reduce VRAM usage when training open-source LLMs?", None),
    # Irrelevant (_ZvnD73m40o)
    ("zv_irr_1", "_ZvnD73m40o", "irrelevant", "What is the best recipe for homemade sourdough bread?", None),
    # Relevant (rtETLWJMgMU)
    ("sp_rel_1", "rtETLWJMgMU", "relevant", "What did Damage Control develop for Jean?", None),
    ("sp_rel_2", "rtETLWJMgMU", "relevant", "What does Spider-Man answer when asked if he is Peter Parker or Spider-Man?", None),
    # Timestamp (rtETLWJMgMU)
    ("sp_ts_1", "rtETLWJMgMU", "timestamp", "When does Frank talk about his sister dying in the room?", None),
    # Follow-up (rtETLWJMgMU)
    (
        "sp_fu_1",
        "rtETLWJMgMU",
        "followup",
        "What did he say kept him alive?",
        [
            HumanMessage(content="Who was talking to Spider-Man?"),
            AIMessage(content="Frank was talking to Spider-Man."),
        ],
    ),
    (
        "sp_fu_2",
        "rtETLWJMgMU",
        "followup",
        "What did he say about his sister?",
        [
            HumanMessage(content="Who was talking to Spider-Man?"),
            AIMessage(content="Frank was talking to Spider-Man."),
        ],
    ),
    (
        "sp_fu_3",
        "rtETLWJMgMU",
        "followup",
        "What did they have to cut through when he came in?",
        [
            HumanMessage(content="Does Frank have a plan for Spider-Man?"),
            AIMessage(content="Yes, Frank tells Spider-Man he has a plan when they are ready to split."),
        ],
    ),
    # Partial (rtETLWJMgMU)
    ("sp_part_1", "rtETLWJMgMU", "partial", "Who directed Spider-Man: Brand New Day and what was the filming location?", None),
    # Irrelevant (rtETLWJMgMU)
    ("sp_irr_1", "rtETLWJMgMU", "irrelevant", "How do you configure a PostgreSQL connection pool in Python?", None),
]


def main() -> None:
    for case_id, video_id, category, question, history in TEST_CASES:
        print(f"=== {case_id} ({category}) | video={video_id} ===")
        print(f"Q: {question}")
        try:
            ans = ask_question(question=question, video_id=video_id, chat_history=history)
            print(f"A: {ans}\n")
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}\n")


if __name__ == "__main__":
    main()
