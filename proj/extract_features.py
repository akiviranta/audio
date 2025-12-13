import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle

def extract_mel_spectrogram(audio_path, sr=22050, n_mels=128, n_fft=2048, hop_length=512):
    """
    Extract mel spectrogram from audio file
    
    Args:
        audio_path: Path to audio file
        sr: Sample rate (22050 Hz is standard)
        n_mels: Number of mel bands (128 is common for CNNs)
        n_fft: FFT window size
        hop_length: Number of samples between successive frames
    
    Returns:
        mel_spectrogram: 2D numpy array (n_mels x time_steps)
    """
    # Load audio
    audio, _ = librosa.load(audio_path, sr=sr)
    
    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length
    )
    
    # Convert to log scale (dB) - more meaningful for neural networks
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    return mel_spec_db


def save_spectrogram_image(mel_spec_db, output_path, sr=22050, hop_length=512):
    """Save mel spectrogram as an image (useful for visualization)"""
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(
        mel_spec_db,
        sr=sr,
        hop_length=hop_length,
        x_axis='time',
        y_axis='mel',
        cmap='viridis'
    )
    plt.colorbar(format='%+2.0f dB')
    plt.title('Mel Spectrogram')
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()


def process_dataset(dataset_dir, output_dir, save_images=False):
    """
    Process entire dataset and extract mel spectrograms
    
    Args:
        dataset_dir: Root directory containing train/test/val folders
        output_dir: Directory to save extracted features
        save_images: Whether to save visualization images
    
    Returns:
        Dictionary with extracted features and labels
    """
    dataset_path = Path(dataset_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    data = {
        'train': {'features': [], 'labels': [], 'filenames': []},
        'test': {'features': [], 'labels': [], 'filenames': []},
        'val': {'features': [], 'labels': [], 'filenames': []}
    }
    
    # Class mapping: 0 = EV, 1 = Combustion
    class_mapping = {
        'mersu_ev': 0,
        'volvo_combustion': 1
    }
    
    splits = ['train', 'test', 'val']
    
    for split in splits:
        print(f"\nProcessing {split} set...")
        split_dir = dataset_path / split
        
        if not split_dir.exists():
            print(f"  Warning: {split_dir} doesn't exist, skipping")
            continue
        
        for class_name, label in class_mapping.items():
            class_dir = split_dir / class_name
            
            if not class_dir.exists():
                print(f"  Warning: {class_dir} doesn't exist, skipping")
                continue
            
            wav_files = list(class_dir.glob("*.wav"))
            print(f"  {class_name}: {len(wav_files)} files")
            
            for i, wav_file in enumerate(wav_files):
                try:
                    # Extract mel spectrogram
                    mel_spec = extract_mel_spectrogram(wav_file)
                    
                    # Store features
                    data[split]['features'].append(mel_spec)
                    data[split]['labels'].append(label)
                    data[split]['filenames'].append(wav_file.name)
                    
                    # Optionally save visualization
                    if save_images and split == 'train' and i < 5:  # Save first 5 from train
                        img_dir = output_path / 'visualizations' / split / class_name
                        img_dir.mkdir(parents=True, exist_ok=True)
                        img_path = img_dir / f"{wav_file.stem}.png"
                        save_spectrogram_image(mel_spec, img_path)
                    
                    if (i + 1) % 20 == 0:
                        print(f"    Processed {i + 1}/{len(wav_files)} files")
                
                except Exception as e:
                    print(f"    Error processing {wav_file.name}: {e}")
    
    # Keep as lists - they have variable length in time dimension
    # Conversion to fixed-size arrays happens in training script
    for split in splits:
        if data[split]['features']:
            # Keep as list, don't convert to array yet
            pass  # Features stay as list of arrays with different shapes
    
    # Save extracted features
    print(f"\nSaving extracted features to {output_path}")
    with open(output_path / 'mel_spectrograms.pkl', 'wb') as f:
        pickle.dump(data, f)
    
    # Print summary
    print("\n" + "="*60)
    print("FEATURE EXTRACTION SUMMARY")
    print("="*60)
    for split in splits:
        if data[split]['features']:
            print(f"{split.capitalize()} set:")
            print(f"  Number of samples: {len(data[split]['features'])}")
            print(f"  Feature shape example: {data[split]['features'][0].shape}")
            print(f"  Labels: {len(data[split]['labels'])} samples")
            print(f"  Class distribution:")
            unique, counts = np.unique(data[split]['labels'], return_counts=True)
            for cls, count in zip(unique, counts):
                cls_name = [k for k, v in class_mapping.items() if v == cls][0]
                print(f"    {cls_name} (label={cls}): {count} samples")
    print("="*60)
    
    return data


if __name__ == "__main__":
    # Configuration
    dataset_dir = Path.home() / "Desktop/dataset"
    output_dir = Path.home() / "Desktop/features"
    
    print("="*60)
    print("MEL SPECTROGRAM FEATURE EXTRACTION")
    print("="*60)
    print(f"Input dataset: {dataset_dir}")
    print(f"Output directory: {output_dir}")
    print()
    print("Parameters:")
    print("  Sample rate: 22050 Hz")
    print("  Mel bands: 128")
    print("  FFT size: 2048")
    print("  Hop length: 512")
    print("="*60)
    
    # Process dataset
    data = process_dataset(
        dataset_dir,
        output_dir,
        save_images=True  # Set to True to save example spectrograms
    )
    
    print(f"\nFeatures saved to: {output_dir / 'mel_spectrograms.pkl'}")
    print("Ready for CNN training!")