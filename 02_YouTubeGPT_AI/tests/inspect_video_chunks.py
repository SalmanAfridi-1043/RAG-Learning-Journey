from app.vectorstore.chroma_store import get_or_create_collection

collection = get_or_create_collection()

video_ids = [
    "DemoVideo01",
    "_ZvnD73m40o",
    "tA-a1P9whqQ",
]

for video_id in video_ids:
    print("\n" + "=" * 80)
    print("VIDEO:", video_id)

    data = collection.get(
        where={"video_id": video_id},
        include=["documents", "metadatas"],
    )

    for index, (document, metadata) in enumerate(
        zip(data["documents"][:3], data["metadatas"][:3])
    ):
        print(f"\nCHUNK: {index}")
        print("TITLE:", metadata.get("title", "Unknown"))
        print(document[:700])
