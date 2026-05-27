import os
import subprocess

files = os.listdir("videos")

for i, file in enumerate(files, start=1):

    if file.endswith(".part"):
        continue

    print(file)

    file_name = os.path.splitext(file)[0]

    tutorial_number = str(i)

    input_path = f"videos/{file}"
    output_path = f"audios/{tutorial_number}_{file_name}.mp3"

    subprocess.run([
        "ffmpeg",
        "-i",
        input_path,
        output_path
    ])