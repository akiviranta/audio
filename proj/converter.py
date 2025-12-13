from pydub import AudioSegment
from pathlib import Path

volvo_input = Path.home() / "Desktop/vittu"
volvo_output = Path.home() / "Desktop/vittuvittu"
volvo_output.mkdir(exist_ok=True)

print(f"Looking for files in: {volvo_input}")
audio_files = (
    list(volvo_input.glob("*.mp4")) + 
    list(volvo_input.glob("*.MP4")) +
    list(volvo_input.glob("*.m4a")) + 
    list(volvo_input.glob("*.M4A"))
)
print(f"Found {len(audio_files)} audio files")

for audio_file in audio_files:
    audio = AudioSegment.from_file(audio_file)
    output_file = volvo_output / f"{audio_file.stem}.wav"
    audio.export(output_file, format="wav")
    print(f"Converted: {audio_file.name}")

print("Done!")
"""
# Process Mersu files
mersu_input = Path.home() / "Desktop/Mersu"
mersu_output = Path.home() / "Desktop/mersu_processed"
mersu_output.mkdir(exist_ok=True)

print(f"Looking for files in: {mersu_input}")
mp4_files = list(mersu_input.glob("*.mp4")) + list(mersu_input.glob("*.MP4"))
print(f"Found {len(mp4_files)} MP4 files in Mersu")

for mp4_file in mp4_files:
    audio = AudioSegment.from_file(mp4_file)
    output_file = mersu_output / f"{mp4_file.stem}.wav"
    audio.export(output_file, format="wav")
    print(f"Converted: {mp4_file.name}")

print("Done!")

"""