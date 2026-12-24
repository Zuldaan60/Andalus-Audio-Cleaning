# Andalus Audio Cleaning

Windows desktop audio cleaning application. Processing is local.

## Included AI engines
- DeepFilterNet2 neural speech denoising for spoken voice and background noise.
- Demucs v4 neural source separation for vocals and accompaniment.
- Both AI engines use CPU mode in the standard installer, so no NVIDIA graphics card is required.

## Audio tools
- AI speech noise removal.
- Traditional noise and wind reduction.
- Audio enhancement and old-recording restoration.
- Vocal/accompaniment separation.
- Original and processed waveform comparison, playback, and WAV export.

## Supported files
WAV, FLAC and OGG input. Export uses 24-bit WAV. MP3 import is not included in this release.

## AI model downloads
The AI libraries are bundled in the Windows installer. DeepFilterNet2 and Demucs model weights are downloaded automatically the first time each AI feature runs. Internet access is required for this first download. After the models are cached, processing runs locally. The Demucs model download is large, and separation can take time on CPU.

## Run from source
Install Python 3.11 (64-bit). Install CPU PyTorch first, then the app:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python main.py
```

## Windows setup
GitHub Actions builds the AI-enabled installer on every push to main. Download the artifact named Andalus-Audio-Cleaning-AI-Windows-Setup from the successful workflow run.

## Privacy
Audio files are processed on your computer. First-use AI model downloads come from the model publishers. Your recordings are not uploaded.
