import logging
import os

from app.main import process_video, stream_question
from app.services.chat_service import update_chat_history
from app.utils.error_utils import get_friendly_error_message

logger = logging.getLogger(__name__)


# -----------------------------
# Terminal UI Helpers
# -----------------------------


def print_separator():
    print("\n" + "─" * 65)


def print_welcome():
    print("\033[96m")
    print("╔═══════════════════════════════════════════════════════════════╗")
    print("║                                                               ║")
    print("║                    YOUTUBE GPT AI                             ║")
    print("║             Your Personal YouTube Assistant                   ║")
    print("║                                                               ║")
    print("╚═══════════════════════════════════════════════════════════════╝")
    print("\033[0m")


def print_help():
    print_separator()
    print("YOUTUBE GPT AI COMMANDS")
    print_separator()
    print("  /help     Show available commands")
    print("  /switch   Switch to another YouTube video")
    print("  /reset    Reset conversation history")
    print("  /clear    Clear terminal screen")
    print("  /exit     Exit YouTubeGPT AI")
    print("  /quit     Exit YouTubeGPT AI")
    print_separator()


def print_video_info(video: dict):
    print_separator()
    print("\033[96mCURRENT VIDEO\033[0m")
    print_separator()

    print(f"  Title:  {video.get('title', 'Unknown Video')}")
    print(f"  ID:     {video.get('video_id', 'Unknown')}")

    status = video.get("status")

    if status == "processed":
        print("\033[92m  Status: Successfully processed\033[0m")
        print(f"  Language: {video.get('language', 'Unknown')}")
        print(f"  Transcript segments: {video.get('total_segments', 0)}")
        print(f"  Chunks stored: {video.get('chunks_stored', 0)}")

    elif status == "already_processed":
        print("\033[92m  Status: Already processed (using stored data)\033[0m")

    print_separator()


def print_user_message(question: str):
    print("\n\033[94mYou\033[0m")
    print(question)


def print_ai_header():
    print("\n\033[96mYouTubeGPT AI\033[0m")
    print()


def print_processing():
    print("\n\033[93mProcessing YouTube video...\033[0m")
    print("Please wait. This may take a moment.")


def clear_terminal():
    os.system("cls" if os.name == "nt" else "clear")


# -----------------------------
# Video Processing
# -----------------------------


def load_video(video_url: str) -> dict | None:
    """
    Process a YouTube video using the existing backend.

    Returns the video information dictionary on success.
    Returns None if processing fails.
    """

    try:
        print_processing()

        result = process_video(video_url)

        print("\033[92m✓ Video is ready!\033[0m")

        print_video_info(result)

        return result

    except Exception as error:
        logger.exception("CLI load_video failed.")
        print(f"\n\033[91m{get_friendly_error_message(error)}\033[0m")

    return None


def get_video_url() -> str | None:
    """
    Ask the user for a YouTube URL.

    Returns None if the user cancels.
    """

    try:
        print("\n\033[96mEnter YouTube Video URL\033[0m")
        video_url = input("> ").strip()

        if video_url.lower() in ["/exit", "/quit"]:
            return None

        if not video_url:
            print("\033[91mPlease enter a YouTube URL.\033[0m")
            return ""

        return video_url

    except KeyboardInterrupt:
        print("\n\nVideo input cancelled.")
        return None


# -----------------------------
# Main Application
# -----------------------------


def main() -> None:

    print_welcome()

    print("\nWelcome! I can answer questions about YouTube videos.")
    print("Enter a YouTube URL to get started.")
    print("Type /exit to close the application.")

    # -----------------------------
    # Initial Video Processing
    # -----------------------------

    video = None

    while video is None:
        video_url = get_video_url()

        if video_url is None:
            print("\n\033[96mYouTubeGPT AI:\033[0m Goodbye! Have a great day.")
            return

        if not video_url:
            continue

        video = load_video(video_url)

    # Active video and conversation state
    active_video_id = video["video_id"]
    chat_history = []

    print("\nYou can now start asking questions about this video.")
    print("Type /help to see available commands.")

    # -----------------------------
    # Conversational Session
    # -----------------------------

    while True:
        try:
            question = input("\n\033[94mYou:\033[0m ").strip()

            if not question:
                continue

            command = question.lower()

            # -----------------------------
            # Chat Commands
            # -----------------------------

            if command in ["/exit", "/quit", "exit", "quit"]:
                print("\n\033[96mYouTubeGPT AI:\033[0m Goodbye! Have a great day.")
                break

            if command == "/help":
                print_help()
                continue

            if command == "/clear":
                clear_terminal()
                print_welcome()
                print_video_info(video)
                print("Conversation is still active.")
                continue

            if command == "/reset":
                chat_history = []

                print("\n\033[92m✓ Conversation history has been reset.\033[0m")
                print("You can start a new conversation about this video.")
                continue

            if command == "/switch":
                print("\nSwitching to another YouTube video...")

                new_video_url = get_video_url()

                if new_video_url is None:
                    print("\nVideo switching cancelled.")
                    continue

                if not new_video_url:
                    print(
                        "\n\033[93mNo URL provided. Keeping the current video.\033[0m"
                    )
                    continue

                new_video = load_video(new_video_url)

                if new_video is None:
                    print(
                        "\n\033[93mKeeping your previous video and conversation.\033[0m"
                    )
                    continue

                # Update active video and reset conversation.
                video = new_video
                active_video_id = video["video_id"]
                chat_history = []

                print("\n\033[92m✓ Video switched successfully!\033[0m")
                print("Your previous conversation history has been reset.")

                continue

            # -----------------------------
            # Generate AI Response
            # -----------------------------

            print_ai_header()

            try:
                chunks = []
                for chunk in stream_question(
                    question=question,
                    video_id=active_video_id,
                    chat_history=chat_history,
                ):
                    print(chunk, end="", flush=True)
                    chunks.append(chunk)

                print("\n")
                answer = "".join(chunks)

                # Save conversation history only after full stream completes.
                chat_history = update_chat_history(
                    question=question,
                    answer=answer,
                    chat_history=chat_history,
                )

            except KeyboardInterrupt:
                print(
                    "\n\n\033[93m[Generation interrupted — partial answer not saved]\033[0m"
                )

            except Exception as error:
                logger.exception("CLI stream_question failed.")
                print(f"\n\033[91m{get_friendly_error_message(error)}\033[0m")

        except KeyboardInterrupt:
            print("\n\nUse /exit to close YouTubeGPT AI.")
            continue

        except EOFError:
            print("\n\n\033[96mYouTubeGPT AI:\033[0m Goodbye!")
            break


if __name__ == "__main__":
    main()
