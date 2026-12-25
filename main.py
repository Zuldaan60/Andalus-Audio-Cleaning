import sys
import tempfile
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
import sounddevice as sd
import os
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPainter, QPen, QColor, QIcon
from PySide6.QtWidgets import *

_DF_CACHE = None

NAVY="#071426"; PANEL="#0d2038"; BLUE="#2878d0"; CYAN="#43c5df"; WHITE="#e8f1fa"

def load_audio(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] > 2: x=x[:,:2]
    return x,sr

def hp(x,sr,cutoff=90):
    from scipy import signal
    sos=signal.butter(3,min(cutoff,sr*.44),btype="highpass",fs=sr,output="sos")
    return signal.sosfiltfilt(sos,x,axis=0).astype(np.float32)

def denoise(x,sr,strength=1.5):
    from scipy import signal
    n=2048 if len(x)>2048 else max(256,2**int(np.floor(np.log2(max(256,len(x))))))
    out=np.zeros_like(x)
    for c in range(x.shape[1]):
        _,_,z=signal.stft(x[:,c],sr,nperseg=n,noverlap=n*3//4)
        mag=np.abs(z); nf=max(1,int(z.shape[1]*.12))
        noise=np.percentile(mag[:,:nf],65,axis=1,keepdims=True)
        gain=np.clip(np.maximum(mag-noise*strength,mag*.08)/(mag+1e-8),.08,1)
        _,y=signal.istft(z*gain,sr,nperseg=n,noverlap=n*3//4)
        m=min(len(x),len(y))
        out[:m,c]=y[:m]
    return out

def enhance(x,sr):
    from scipy import signal
    y=hp(x,sr,75)
    sos=signal.butter(2,[140,min(6500,sr*.42)],btype="bandpass",fs=sr,output="sos")
    y=.72*y+.28*signal.sosfiltfilt(sos,y,axis=0)
    a=np.abs(y); y=np.sign(y)*np.where(a>.22,.22+(a-.22)*.42,a)
    return (y*min(1,.92/(np.max(np.abs(y))+1e-8))).astype(np.float32)

def ai_denoise(x,sr,strength=50):
    global _DF_CACHE
    try:
        import torch
        from df.enhance import enhance as df_enhance, init_df
        from scipy.signal import resample_poly
    except Exception as e:
        raise RuntimeError("AI speech cleanup is not installed in this build. Reinstall the complete AI-enabled setup. Details: "+str(e))
    if _DF_CACHE is None:
        torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) // 2)))
        _DF_CACHE = init_df(default_model="DeepFilterNet2", log_file=None)[:2]
    model, df_state = _DF_CACHE
    target_sr = int(df_state.sr())
    channels = []
    for ch in range(x.shape[1]):
        source = x[:,ch]
        if sr != target_sr:
            from math import gcd
            g=gcd(int(sr),target_sr)
            source=resample_poly(source,target_sr//g,int(sr)//g).astype(np.float32)
        channels.append(source)
    width=min(map(len,channels))
    tensor=torch.from_numpy(np.stack([v[:width] for v in channels]).astype(np.float32))
    with torch.inference_mode():
        cleaned=df_enhance(model,df_state,tensor,pad=True,atten_lim_db=float(strength)*0.4)
    result=cleaned.detach().cpu().numpy().T.astype(np.float32)
    if target_sr != sr:
        from math import gcd
        g=gcd(target_sr,int(sr))
        result=resample_poly(result,int(sr)//g,target_sr//g,axis=0).astype(np.float32)
    n=min(len(x),len(result))
    output=np.zeros_like(x,dtype=np.float32)
    output[:n]=result[:n]
    return output

def separate_stems(x,sr):
    try:
        import torch
        torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) // 2)))
    except Exception:
        pass
    base=Path(tempfile.mkdtemp(prefix="andalus_stems_"))
    source=base/"source.wav"
    sf.write(str(source),x,sr)
    output=base/"output"
    try:
        from demucs.separate import main as demucs_main
        previous_argv=sys.argv[:]
        sys.argv=["demucs","--two-stems=vocals","-d","cpu","-o",str(output),str(source)]
        try:
            demucs_main()
        finally:
            sys.argv=previous_argv
    except ImportError as e:
        raise RuntimeError("Demucs AI engine is missing from this installation: "+str(e))
    except Exception as e:
        raise RuntimeError("Demucs AI separation failed: "+str(e))
    folder=output/"htdemucs"/"source"
    vocals=folder/"vocals.wav"
    instrumental=folder/"no_vocals.wav"
    if not vocals.exists() or not instrumental.exists():
        raise RuntimeError("Demucs finished, but its output stems were not found.")
    vocal_data,_=sf.read(str(vocals),dtype="float32",always_2d=True)
    return vocal_data,str(instrumental)

def process(x,sr,mode,strength):
    from scipy import signal
    level=float(np.clip(strength,0,100))/100.0
    if mode=="AI speech noise removal": return ai_denoise(x,sr,strength)
    if mode=="Noise removal": return denoise(hp(x,sr,100),sr,.35+level*2.8)
    if mode=="Wind removal": return denoise(hp(x,sr,150),sr,.4+level*2.8)
    if mode=="Audio enhancement":
        polished=enhance(x,sr)
        return ((1.0-level)*x+level*polished).astype(np.float32)
    if mode=="Old audio restoration":
        y=denoise(x,sr,.4+level*2.8); y=hp(y,sr,55)
        for c in range(y.shape[1]):
            med=signal.medfilt(y[:,c],5)
            mask=np.abs(y[:,c]-med)>max(.035,float(np.std(y[:,c]))*5.5)
            y[mask,c]=med[mask]
        return enhance(y,sr)
    if mode=="Vocal / music separation":
        return separate_stems(x,sr)
    return x.copy()

class AudioLoadJob(QThread):
    success=Signal(object,int,str); error=Signal(str)
    def __init__(self,path):
        super().__init__(); self.path=path
    def run(self):
        try:
            x,sr=load_audio(self.path)
            self.success.emit(x,sr,self.path)
        except Exception as e:
            self.error.emit(str(e))

class Job(QThread):
    success=Signal(object,str); error=Signal(str)
    def __init__(self,x,sr,mode,strength):
        super().__init__(); self.x=x; self.sr=sr; self.mode=mode; self.strength=strength
    def run(self):
        try: self.success.emit(process(self.x,self.sr,self.mode,self.strength),self.mode)
        except Exception as e: self.error.emit(str(e))

class Wave(QWidget):
    def __init__(self,color):
        super().__init__(); self.color=QColor(color); self.values=np.zeros(400); self.setMinimumHeight(90)
    def set_data(self,x):
        if x is None: self.values=np.zeros(400)
        else:
            mono=x.mean(axis=1); parts=np.array_split(mono,min(700,len(mono)))
            self.values=np.array([np.max(np.abs(p)) for p in parts])
        self.update()
    def paintEvent(self,e):
        p=QPainter(self); p.fillRect(self.rect(),QColor(PANEL)); mid=self.height()/2
        p.setPen(QPen(QColor("#29445f"),1)); p.drawLine(0,int(mid),self.width(),int(mid))
        p.setPen(QPen(self.color,1.4)); step=self.width()/max(1,len(self.values))
        for i,v in enumerate(self.values):
            h=max(1,float(v)*self.height()*.43); p.drawLine(int(i*step),int(mid-h),int(i*step),int(mid+h))

class App(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("Andalus Audio Cleaning"); self.resize(980,650); self.setMinimumSize(820,560)
        self.x=None; self.cleaned=None; self.sr=44100; self.job=None; self.load_job=None; self.instrumental_path=None
        self.ui()
    def ui(self):
        self.setStyleSheet(f"""
        QWidget{{background:{NAVY};color:{WHITE};font-family:Segoe UI;font-size:13px}}
        QGroupBox{{background:{PANEL};border:1px solid #1b3a59;border-radius:12px;margin-top:12px;padding:14px;font-weight:700;color:#b9d8f1}}
        QGroupBox::title{{subcontrol-origin:margin;left:14px;padding:0 6px}}
        QPushButton{{background:#102944;border:1px solid #244768;border-radius:8px;padding:11px;color:{WHITE};font-weight:600}}
        QPushButton:hover{{border-color:{CYAN}}}
        QPushButton#primary{{background:{BLUE};border:0}}
        QComboBox{{background:#102944;border:1px solid #315475;border-radius:7px;padding:9px}}
        QSlider::groove:horizontal{{height:5px;background:#29445f}}
        QSlider::handle:horizontal{{background:{CYAN};width:15px;margin:-5px 0;border-radius:7px}}
        QLabel#muted{{color:#91a8bf;font-size:11px}}
        """)
        root=QWidget(); self.setCentralWidget(root); v=QVBoxLayout(root); v.setContentsMargins(24,22,24,22)
        head=QHBoxLayout(); brand=QVBoxLayout(); title=QLabel("ANDALUS  <span style='color:#43c5df'>AUDIO</span>"); title.setStyleSheet("font-size:26px;font-weight:800")
        brand.addWidget(title); tagline=QLabel("CLEANING STUDIO  ·  Professional audio tools"); tagline.setObjectName("muted"); brand.addWidget(tagline)
        head.addLayout(brand); head.addStretch(); op=QPushButton("＋  Open audio"); op.setObjectName("primary"); op.clicked.connect(self.open); self.open_btn=op; head.addWidget(op); v.addLayout(head)
        self.file=QLabel("No audio selected. Open a WAV, FLAC or OGG file."); self.file.setStyleSheet(f"background:{PANEL};padding:13px;border-radius:8px"); v.addWidget(self.file)
        split=QSplitter(Qt.Orientation.Horizontal); left=QWidget(); ll=QVBoxLayout(left)
        tools=QGroupBox("AUDIO TOOLS"); g=QVBoxLayout(tools); self.mode=QComboBox()
        self.mode.addItems(["AI speech noise removal","Noise removal","Wind removal","Audio enhancement","Old audio restoration","Vocal / music separation"]); self.mode.setCurrentText("Noise removal"); g.addWidget(QLabel("Choose processing mode")); g.addWidget(self.mode)
        self.strength_label=QLabel("Filter level · 50%"); g.addWidget(self.strength_label)
        self.strength=QSlider(Qt.Orientation.Horizontal); self.strength.setRange(0,100); self.strength.setValue(50)
        self.strength.setToolTip("Choose how strongly Andalus processes your recording. Start at 30 to 50 percent, then compare.")
        self.strength.valueChanged.connect(self.update_strength_label); g.addWidget(self.strength)
        self.mode.currentTextChanged.connect(self.update_strength_label)
        self.level_hint=QLabel("Balanced. Raise the level for more noise removal, or lower it to preserve more of your natural voice.")
        self.level_hint.setObjectName("muted"); self.level_hint.setWordWrap(True); g.addWidget(self.level_hint)
        run=QPushButton("✦  Clean audio"); run.setObjectName("primary"); run.clicked.connect(self.start); g.addWidget(run); self.run_btn=run; ll.addWidget(tools)
        compare=QGroupBox("LISTEN & COMPARE"); cg=QVBoxLayout(compare); row=QHBoxLayout()
        b=QPushButton("▶ Play original"); b.clicked.connect(lambda:self.play(self.x)); row.addWidget(b)
        b=QPushButton("▶ Play cleaned"); b.clicked.connect(lambda:self.play(self.cleaned)); row.addWidget(b)
        b=QPushButton("■ Stop"); b.clicked.connect(lambda:sd.stop()); row.addWidget(b); cg.addLayout(row)
        export=QPushButton("↓ Export cleaned audio"); export.clicked.connect(self.export); cg.addWidget(export)
        self.export_instrumental_btn=QPushButton("↓ Export accompaniment stem"); self.export_instrumental_btn.clicked.connect(self.export_instrumental); self.export_instrumental_btn.setEnabled(False); cg.addWidget(self.export_instrumental_btn)
        ll.addWidget(compare); ll.addStretch()
        right=QWidget(); rl=QVBoxLayout(right)
        a=QGroupBox("01  ORIGINAL AUDIO"); al=QVBoxLayout(a); self.wa=Wave(CYAN); al.addWidget(self.wa); self.ai=QLabel("Waiting for audio"); self.ai.setObjectName("muted"); al.addWidget(self.ai); rl.addWidget(a)
        c=QGroupBox("02  CLEANED AUDIO"); cl=QVBoxLayout(c); self.wc=Wave("#58d6a3"); cl.addWidget(self.wc); self.ci=QLabel("Processed waveform appears here"); self.ci.setObjectName("muted"); cl.addWidget(self.ci); rl.addWidget(c)
        self.status=QLabel("Ready when you are."); self.status.setStyleSheet(f"color:{CYAN}"); rl.addWidget(self.status)
        split.addWidget(left); split.addWidget(right); split.setSizes([380,680]); v.addWidget(split,1)
        foot=QLabel("LOCAL PROCESSING  ·  Your recordings stay on this computer"); foot.setObjectName("muted"); foot.setAlignment(Qt.AlignmentFlag.AlignCenter); v.addWidget(foot)
    def update_strength_label(self,*args):
        n=self.strength.value()
        mode=self.mode.currentText()
        if mode=="AI speech noise removal":
            self.strength_label.setText(f"AI noise reduction · {n}%  ({n*.4:.0f} dB limit)")
            self.level_hint.setText("Controls DeepFilterNet AI noise suppression. Lower levels preserve room tone and natural voice. Higher levels remove more background noise but risk voice artifacts.")
        elif mode=="Audio enhancement":
            self.strength_label.setText(f"Enhancement mix · {n}%")
            self.level_hint.setText("Controls how much enhancement is mixed into the original recording. Lower levels keep the original tone.")
        elif mode=="Vocal / music separation":
            self.strength_label.setText("Separation level · AI model")
            self.level_hint.setText("Demucs performs source separation with its trained model. This slider does not change the model's separation strength.")
        else:
            self.strength_label.setText(f"Filter strength · {n}%")
            self.level_hint.setText("Controls noise reduction strength. Start around 30 to 50 percent, then listen and raise it only as needed.")
    def open(self):
        path,_=QFileDialog.getOpenFileName(self,"Open audio","","Audio (*.wav *.flac *.ogg)")
        if not path:return
        if self.load_job and self.load_job.isRunning():
            return
        self.open_btn.setEnabled(False)
        self.file.setText(f"Loading {Path(path).name} in background...")
        self.status.setText("Reading audio file. The window stays responsive.")
        self.load_job=AudioLoadJob(path)
        self.load_job.success.connect(self.loaded_audio)
        self.load_job.error.connect(self.load_failed)
        self.load_job.start()
    def loaded_audio(self,x,sr,path):
        self.x=x; self.sr=sr; self.cleaned=None; self.path=path
        self.wa.set_data(self.x); self.wc.set_data(None)
        self.file.setText(f"{Path(path).name}   ·   {self.sr:,} Hz   ·   {len(self.x)/self.sr:.1f} seconds")
        self.ai.setText(f"{len(self.x):,} samples · {self.x.shape[1]} channel(s)"); self.ci.setText("Waiting for processing")
        self.status.setText("Audio loaded. Choose a tool and press Clean audio.")
        self.open_btn.setEnabled(True)
    def load_failed(self,msg):
        self.file.setText("Could not load audio file.")
        self.status.setText("Open another audio file.")
        self.open_btn.setEnabled(True)
        QMessageBox.critical(self,"Open failed",msg)
    def start(self):
        if self.x is None: QMessageBox.information(self,"Open audio first","Please open an audio file."); return
        if self.job and self.job.isRunning():return
        self.run_btn.setEnabled(False); self.status.setText("Processing audio...")
        self.job=Job(self.x.copy(),self.sr,self.mode.currentText(),self.strength.value())
        self.job.success.connect(self.finished); self.job.error.connect(self.failed); self.job.start()
    def finished(self,result,mode):
        if mode=="Vocal / music separation":
            self.cleaned,self.instrumental_path=result
            self.export_instrumental_btn.setEnabled(True)
            self.ci.setText(f"{len(self.cleaned):,} samples · Separated vocal stem")
            self.status.setText("Separation complete. Vocal stem is ready, and accompaniment stem is available to export.")
        else:
            self.cleaned=result; self.instrumental_path=None; self.export_instrumental_btn.setEnabled(False)
            self.ci.setText(f"{len(result):,} samples · {mode}")
            self.status.setText("Complete. Listen to both versions or export your cleaned audio.")
        self.wc.set_data(self.cleaned); self.run_btn.setEnabled(True)
    def failed(self,msg):
        self.status.setText("Processing could not finish."); self.run_btn.setEnabled(True); QMessageBox.warning(self,"Processing error",msg)
    def play(self,x):
        if x is None: QMessageBox.information(self,"No audio","This audio version is not ready."); return
        try: sd.stop(); sd.play(x,self.sr); self.status.setText("Playing audio...")
        except Exception as e: QMessageBox.warning(self,"Playback error",str(e))
    def export(self):
        if self.cleaned is None: QMessageBox.information(self,"Nothing to export","Clean an audio file first."); return
        name=Path(getattr(self,"path","audio")).stem+"_cleaned.wav"
        path,_=QFileDialog.getSaveFileName(self,"Export cleaned audio",name,"WAV (*.wav)")
        if path:
            if not path.lower().endswith(".wav"):path+=".wav"
            try:
                peak=float(np.max(np.abs(self.cleaned)))
                y=self.cleaned*(.999/peak) if peak>.999 else self.cleaned
                sf.write(path,y,self.sr,subtype="PCM_24"); QMessageBox.information(self,"Export complete","Saved to:\n"+path)
            except Exception as e: QMessageBox.critical(self,"Export failed",str(e))
    def export_instrumental(self):
        if not self.instrumental_path or not Path(self.instrumental_path).exists():
            QMessageBox.information(self,"No accompaniment stem","Run Vocal / music separation first."); return
        path,_=QFileDialog.getSaveFileName(self,"Export accompaniment","Andalus_Accompaniment.wav","WAV (*.wav)")
        if path:
            if not path.lower().endswith(".wav"): path+=".wav"
            try:
                import shutil
                shutil.copy2(self.instrumental_path,path)
                QMessageBox.information(self,"Export complete","Accompaniment saved to:\\n"+path)
            except Exception as e: QMessageBox.critical(self,"Export failed",str(e))
    def closeEvent(self,event):
        sd.stop()
        if self.job and self.job.isRunning():self.job.wait(1500)
        if self.load_job and self.load_job.isRunning():self.load_job.wait(1500)
        event.accept()

if __name__=="__main__":
    app=QApplication(sys.argv); app.setApplicationName("Andalus Audio Cleaning")
    base=Path(getattr(sys,"_MEIPASS",Path(sys.executable).parent if getattr(sys,"frozen",False) else Path(__file__).parent))
    icon_path=base/"assets"/"andalus.ico"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    win=App(); win.show(); sys.exit(app.exec())
