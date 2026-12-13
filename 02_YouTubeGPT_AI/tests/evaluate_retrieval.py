import json
from pathlib import Path
from statistics import mean

from app.core.embeddings import embeddings
from app.vectorstore.chroma_store import get_or_create_collection

DATASET_PATH = Path(__file__).parent / "retrieval_eval_dataset.json"
TOP_K_VALUES = [2, 3, 4, 5]
MAX_DISTANCE_VALUES = [0.8, 0.95, 1.05, 1.2, 1.3]


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    questions = dataset["questions"]
    collection = get_or_create_collection("youtube_transcripts")

    # Query once per question at max(TOP_K_VALUES) to avoid redundant embedding calls
    max_k = max(TOP_K_VALUES)
    raw_results = []
    cross_video_leaks = 0

    for item in questions:
        q_vec = embeddings.embed_query(item["question"])
        res = collection.query(
            query_embeddings=[q_vec],
            n_results=max_k,
            where={"video_id": item["video_id"]},
            include=["metadatas", "distances"],
        )
        ids = res["ids"][0] if res["ids"] else []
        distances = res["distances"][0] if res["distances"] else []
        metadatas = res["metadatas"][0] if res["metadatas"] else []

        for meta in metadatas:
            if meta.get("video_id") != item["video_id"]:
                cross_video_leaks += 1

        raw_results.append((item, ids, distances))

    # Distance stats by category
    rel_dists = []
    part_dists = []
    irr_dists = []
    for item, _ids, distances in raw_results:
        if not distances:
            continue
        top1_dist = distances[0]
        if item["should_retrieve"]:
            rel_dists.append(top1_dist)
        elif item["category"] == "partially_relevant":
            part_dists.append(top1_dist)
        else:
            irr_dists.append(top1_dist)

    print("=== DISTANCE SUMMARY (Top-1) ===")
    print(f"Relevant (n={len(rel_dists)}):           min={min(rel_dists):.4f}, mean={mean(rel_dists):.4f}, max={max(rel_dists):.4f}")
    print(f"Partially relevant (n={len(part_dists)}): min={min(part_dists):.4f}, mean={mean(part_dists):.4f}, max={max(part_dists):.4f}")
    print(f"Fully irrelevant (n={len(irr_dists)}):   min={min(irr_dists):.4f}, mean={mean(irr_dists):.4f}, max={max(irr_dists):.4f}")
    print(f"Cross-video leaks: {cross_video_leaks}\n")

    # Grid evaluation
    print("=== GRID EVALUATION ===")
    header = f"{'TOP_K':>5} | {'MAX_DIST':>8} | {'Hit Rate':>10} | {'Mean Rank':>9} | {'Irr Rej':>10} | {'Part Rej':>10}"
    print(header)
    print("-" * len(header))

    relevant_items = [r for r in raw_results if r[0]["should_retrieve"]]
    irrelevant_items = [r for r in raw_results if r[0]["category"] == "irrelevant"]
    partial_items = [r for r in raw_results if r[0]["category"] == "partially_relevant"]

    for top_k in TOP_K_VALUES:
        for max_dist in MAX_DISTANCE_VALUES:
            hits = 0
            ranks = []
            for item, ids, distances in relevant_items:
                filtered_ids = [
                    cid for cid, d in zip(ids[:top_k], distances[:top_k]) if d <= max_dist
                ]
                expected = set(item["expected_chunk_ids"])
                matched_ranks = [
                    idx + 1 for idx, cid in enumerate(filtered_ids) if cid in expected
                ]
                if matched_ranks:
                    hits += 1
                    ranks.append(matched_ranks[0])

            irr_rejected = sum(
                1
                for _item, ids, distances in irrelevant_items
                if not [cid for cid, d in zip(ids[:top_k], distances[:top_k]) if d <= max_dist]
            )
            part_rejected = sum(
                1
                for _item, ids, distances in partial_items
                if not [cid for cid, d in zip(ids[:top_k], distances[:top_k]) if d <= max_dist]
            )

            hit_rate = hits / len(relevant_items) if relevant_items else 0.0
            mean_rank = f"{mean(ranks):.2f}" if ranks else "N/A"
            irr_rate = irr_rejected / len(irrelevant_items) if irrelevant_items else 0.0
            part_rate = part_rejected / len(partial_items) if partial_items else 0.0

            print(
                f"{top_k:>5} | {max_dist:>8.2f} | {hit_rate:>9.1%} | {mean_rank:>9} | {irr_rate:>9.1%} | {part_rate:>9.1%}"
            )


if __name__ == "__main__":
    main()
