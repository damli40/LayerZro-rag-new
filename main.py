import os

from collections import defaultdict
from dotenv import load_dotenv
from scan_client import summarize_wallet, get_message_count_last_30d


from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

from rag_chain import ask_lz


load_dotenv()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

chat_history = defaultdict(list)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = (
        "Omnichain LZ Assistant online.\n"
        "Ask me about LayerZero, and I will answer using official docs."
    )
    await update.message.reply_text(msg)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = (update.message.text or "").strip()
    if not user_text:
        return

    chat_id = update.message.chat_id

    await update.message.chat.send_action(ChatAction.TYPING)

    # Get this chat's history
    history = chat_history[chat_id]

    if user_text.lower().startswith(("analyze ", "check ")) and "0x" in user_text:
        address = user_text.split()[-1]
        summary = summarize_wallet(address)
        await update.message.reply_text(summary)
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": summary})
        return

    if "last month" in user_text.lower() and "volume" in user_text.lower():
        msg = get_message_count_last_30d()
        await update.message.reply_text(msg)
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": msg})
        return

    try:
        answer = ask_lz(user_text, history)
    except Exception as e:
        print(f"Error: {e}")
        answer = "Something broke on my side. Check logs."

    # Save this turn into history
    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": answer})

    await update.message.reply_text(answer)



def main():
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN in .env")

    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("Bot running...")
    app.run_polling()


if __name__ == "__main__":
    main()
