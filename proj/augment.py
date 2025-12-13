import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
import random

def pitch_shift(audio, sr, n_steps):
    """Shift pitch by n_steps semitones"""
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)

def add_noise(audio, noise_factor):
    """Add random Gaussian noise"""
    noise = np.random.randn(len(audio))
    return audio + noise_factor * noise

def change_volume(audio, gain_db):
    """Change volume by gain_db decibels"""
    return audio * (10 ** (gain_db / 20))

def time_stretch(audio, sr, rate):
    """Speed up or slow down audio without changing pitch"""
    return librosa.effects.time_stretch(audio, rate=rate)

def augment_training_sample(audio, sr, sample_idx, n_augmentations=15):
    """Generate multiple augmented versions with random variations"""
    augmentations = []
    
    for i in range(n_augmentations):
        aug = audio.copy()
        
        # Random pitch shift between -4 and +4 semitones
        pitch_steps = random.uniform(-4, 4)
        aug = pitch_shift(aug, sr, n_steps=pitch_steps)
        
        # Random time stretch (speed) between 0.9x and 1.1x
        stretch_rate = random.uniform(0.9, 1.1)
        aug = time_stretch(aug, sr, rate=stretch_rate)
        
        # Random noise level (simulates different recording conditions)
        noise_factor = random.uniform(0.001, 0.010)
        aug = add_noise(aug, noise_factor)
        
        # Random volume change between -8dB and +8dB
        gain_db = random.uniform(-8, 8)
        aug = change_volume(aug, gain_db)
        
        augmentations.append((aug, f"aug_{i:02d}.wav"))
    
    return augmentations

def prepare_dataset(input_dir, output_base, class_name, train_count=10, test_count=5, val_count=5, augmentations_per_train=15):
    """
    Split data into train/test/val and augment training data
    
    Args:
        input_dir: Directory with processed WAV files
        output_base: Base directory for output
        class_name: Name of the class (volvo_combustion or mersu_ev)
        train_count: Number of samples for training (will be augmented)
        test_count: Number of samples for testing (no augmentation)
        val_count: Number of samples for validation (no augmentation)
        augmentations_per_train: Number of augmented versions per training file
    """
    input_path = Path(input_dir)
    
    # Get all WAV files
    all_files = sorted(list(input_path.glob("*.wav")))
    total_files = len(all_files)
    
    print(f"\nProcessing {class_name}:")
    print(f"  Total files: {total_files}")
    
    needed = train_count + test_count + val_count
    if total_files < needed:
        print(f"  Error: Need {needed} files but only have {total_files}")
        return 0, 0, 0
    
    # Randomly split into train/test/val
    random.seed(42)  
    shuffled = all_files.copy()
    random.shuffle(shuffled)
    
    train_files = shuffled[:train_count]
    test_files = shuffled[train_count:train_count+test_count]
    val_files = shuffled[train_count+test_count:train_count+test_count+val_count]
    
    print(f"  Train files: {len(train_files)}")
    print(f"  Test files: {len(test_files)}")
    print(f"  Val files: {len(val_files)}")
    
    # Create output directories
    test_dir = Path(output_base) / "test" / class_name
    train_dir = Path(output_base) / "train" / class_name
    val_dir = Path(output_base) / "val" / class_name
    test_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy test files (original, no augmentation)
    print(f"  Copying test files...")
    for test_file in test_files:
        audio, sr = librosa.load(test_file, sr=None)
        output_file = test_dir / test_file.name
        sf.write(output_file, audio, sr)
    
    # Copy validation files (original, no augmentation)
    print(f"  Copying validation files...")
    for val_file in val_files:
        audio, sr = librosa.load(val_file, sr=None)
        output_file = val_dir / val_file.name
        sf.write(output_file, audio, sr)
    
    # Process training files with augmentation
    print(f"  Augmenting training files (creating {augmentations_per_train} versions each)...")
    train_sample_count = 0
    
    for idx, train_file in enumerate(train_files):
        audio, sr = librosa.load(train_file, sr=None)
        
        # Save original
        original_out = train_dir / f"{train_file.stem}_original.wav"
        sf.write(original_out, audio, sr)
        train_sample_count += 1
        
        # Generate augmented versions
        augmentations = augment_training_sample(audio, sr, idx, n_augmentations=augmentations_per_train)
        
        for aug_audio, aug_name in augmentations:
            aug_out = train_dir / f"{train_file.stem}_{aug_name}"
            sf.write(aug_out, aug_audio, sr)
            train_sample_count += 1
        
        print(f"    {train_file.name}: 1 original + {augmentations_per_train} augmented = {augmentations_per_train + 1} samples")
    
    print(f"  Total training samples: {train_sample_count}")
    return len(test_files), len(val_files), train_sample_count


# Main execution
print("="*60)
print("DATASET PREPARATION")
print("="*60)

output_base = Path.home() / "Desktop/dataset"

# Process Volvo (Combustion class)
volvo_input = Path.home() / "Desktop/volvo_processed"
volvo_test, volvo_val, volvo_train = prepare_dataset(
    volvo_input, 
    output_base, 
    class_name="volvo_combustion",
    train_count=10,
    test_count=5,
    val_count=5,
    augmentations_per_train=25  # Creates n augmented versions per file
)

# Process Mersu (EV class)
mersu_input = Path.home() / "Desktop/mersu_processed"
mersu_test, mersu_val, mersu_train = prepare_dataset(
    mersu_input,
    output_base,
    class_name="mersu_ev",
    train_count=10,
    test_count=5,
    val_count=5,
    augmentations_per_train=25
)

# Summary
print("\n" + "="*60)
print("DATASET SUMMARY")
print("="*60)
print(f"Test set:")
print(f"  Volvo (Combustion): {volvo_test} samples")
print(f"  Mersu (EV): {mersu_test} samples")
print(f"  Total: {volvo_test + mersu_test} samples")
print()
print(f"Validation set:")
print(f"  Volvo (Combustion): {volvo_val} samples")
print(f"  Mersu (EV): {mersu_val} samples")
print(f"  Total: {volvo_val + mersu_val} samples")
print()
print(f"Training set:")
print(f"  Volvo (Combustion): {volvo_train} samples")
print(f"  Mersu (EV): {mersu_train} samples")
print(f"  Total: {volvo_train + mersu_train} samples")
print()
print(f"Dataset saved to: {output_base}")
print("="*60)