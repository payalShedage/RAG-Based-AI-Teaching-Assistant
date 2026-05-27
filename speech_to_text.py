import whisper
import json

model = whisper.load_model("base")

result = model.transcribe(
    audio="audio/sample.mp3",
    language="hi",
    task="translate"
)

chunks = []

for segment in result["segments"]:
    chunks.append({
        "start": segment["start"],
        "end": segment["end"],
        "text": segment["text"]
    })

with open("output.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, indent=4, ensure_ascii=False)

print("Transcription completed")