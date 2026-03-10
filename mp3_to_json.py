import whisper
import json
import os
import torch


# 1️⃣ Load Whisper model once (heavy operation)
model = whisper.load_model("medium", device="cuda")


# 2️⃣ Ensure output folder exists
os.makedirs("json", exist_ok=True)


# 3️⃣ Get list of all files inside audios folder
audios = os.listdir("audios")


# 4️⃣ Loop through each file
for audio in audios:

    # 5️⃣ Skip files that are not mp3
    if not audio.endswith(".mp3"):
        continue

    # 6️⃣ Ensure filename follows title_number.mp3 format
    if "_" not in audio:
        continue

    print(f"Started processing file: {audio}")

    # 7️⃣ Remove .mp3 extension
    base_audio = audio[:-4]

    # 8️⃣ Safely split title and number (max 1 split)
    title, number = base_audio.split("_", 1)

    print("Video Number:", number)
    print("Title:", title)


    # 9️⃣ Transcribe Hindi audio → English text
    result = model.transcribe(
        audio=f"audios/{audio}",
        language="hi",
        task="translate",
        word_timestamps=False
    )


    # 🔟 Merge small Whisper segments into ~25 second chunks
    chunks = []
    current_text = ""
    start_time = None
    end_time = None

    for segment in result["segments"]:

        # 1️⃣1️⃣ Set start time only once per chunk
        if start_time is None:
            start_time = segment["start"]

        # 1️⃣2️⃣ Accumulate text from segments
        current_text += segment["text"].strip() + " "
        end_time = segment["end"]

        # 1️⃣3️⃣ If duration reaches 25 seconds → save chunk
        if end_time - start_time >= 25:
            chunks.append({
                "number": number,
                "title": title,
                "start": start_time,
                "end": end_time,
                "text": current_text.strip()
            })

            # 1️⃣4️⃣ Reset for next chunk
            current_text = ""
            start_time = None
            end_time = None


    # 1️⃣5️⃣ Save leftover text after loop ends
    if current_text:
        chunks.append({
            "number": number,
            "title": title,
            "start": start_time,
            "end": end_time,
            "text": current_text.strip()
        })


    # 1️⃣6️⃣ Prepare final structured JSON
    chunk_meta_data = {
        "video_title": title,
        "video_number": number,
        "chunks": chunks,
        "full_text": result["text"]
    }


    # 1️⃣7️⃣ Save JSON file
    with open(f"json/{base_audio}.json", "w", encoding="utf-8") as f:
        json.dump(chunk_meta_data, f, indent=4, ensure_ascii=False)


    # 1️⃣8️⃣ Clear GPU memory cache
    torch.cuda.empty_cache()


print("All files processed successfully.")