# Andalus Audio Cleaning

Windows desktop audio editor with a dark navy interface. Audio processing runs locally on your computer.

## Features
- Background noise reduction with spectral noise gating.
- Wind and low-frequency rumble reduction.
- Audio enhancement with filtering and gentle compression.
- Basic old-recording restoration and isolated-click reduction.
- Original and processed waveforms, playback comparison, and WAV export.
- Optional AI vocal and accompaniment separation through Demucs.

## Supported input
WAV, FLAC and OGG. Export is 24-bit WAV. MP3 import is not included in this initial release.

## Run from source
Install Python 3.11 (64-bit), then run:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Optional AI separation
Install separately with `pip install -r requirements-separation.txt`. Demucs and its model weights are large and are not bundled in the lightweight Windows installer. On first use, Demucs downloads its model weights. The app saves the vocal stem as the cleaned version and offers a separate export for the accompaniment stem.

## Windows installer
Push to main or manually run the Build Windows Installer workflow in GitHub Actions. Download the artifact named Andalus-Audio-Cleaning-Windows-Setup.

## Privacy and audio quality
Audio processing runs locally. Recordings are not uploaded. Noise reduction strength depends on the recording, so listen to the before/after result before export.
