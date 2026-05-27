import whisper
import json
import os

# Load Whisper model
model = whisper.load_model("small")
# Create output folder
os.makedirs("jsons", exist_ok=True)

# Read audio files
audios = os.listdir("audios")

for audio in audios:

    if "_" in audio:

        # Split only first "_"
        number, remaining = audio.split("_", 1)

        # Remove extension
        title = os.path.splitext(remaining)[0]

        print(number, title)

        # Full audio path
        audio_path = os.path.join("audios", audio)

        # Transcribe
        result = model.transcribe(
            audio=audio_path,
            language="hi",
            task="translate",
            word_timestamps=False
        )

        chunks = []

        for segment in result["segments"]:

            chunks.append({
                "number": number,
                "title": title,
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"]
            })

        chunks_with_metadata = {
            "chunks": chunks,
            "text": result["text"]
        }

        # Save JSON
        json_file = os.path.join("jsons", f"{title}.json")

        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(
                chunks_with_metadata,
                f,
                ensure_ascii=False,
                indent=4
            )

        print("Saved:", json_file)