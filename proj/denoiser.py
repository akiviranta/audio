import noisereduce as nr
import librosa
import soundfile as sf
from pathlib import Path

# Denoise Volvo files
volvo_input = Path.home() / "Desktop/volvo_processed"
volvo_output = Path.home() / "Desktop/volvo_denoised"
volvo_output.mkdir(exist_ok=True)

for wav_file in volvo_input.glob("*.wav"):
    # Load audio
    audio, sr = librosa.load(wav_file, sr=None)
    
    # Apply noise reduction (stationary means tire/road noise is constant)
    denoised = nr.reduce_noise(y=audio, sr=sr, stationary=True, prop_decrease=0.6)
    
    # Save denoised audio
    output_file = volvo_output / wav_file.name
    sf.write(output_file, denoised, sr)
    print(f"Denoised: {wav_file.name}")

# Denoise Mersu files
mersu_input = Path.home() / "Desktop/mersu_processed"
mersu_output = Path.home() / "Desktop/mersu_denoised"
mersu_output.mkdir(exist_ok=True)

for wav_file in mersu_input.glob("*.wav"):
    audio, sr = librosa.load(wav_file, sr=None)
    denoised = nr.reduce_noise(y=audio, sr=sr, stationary=True, prop_decrease=0.6)
    output_file = mersu_output / wav_file.name
    sf.write(output_file, denoised, sr)
    print(f"Denoised: {wav_file.name}")

print("Done!")