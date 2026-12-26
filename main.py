import sys
import tempfile
import base64
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
import sounddevice as sd
import os
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QPainter, QPen, QColor, QIcon
from PySide6.QtWidgets import *

_DF_CACHE = None

NAVY="#061b13"; PANEL="#0d2a1d"; BLUE="#167a4b"; CYAN="#36d69a"; WHITE="#e8fff2"

def load_audio(path):
    path=str(path)
    errors=[]
    suffix=Path(path).suffix.lower()
    if suffix != ".mp3":
        try:
            x,sr=sf.read(path,dtype="float32",always_2d=True)
            x=np.asarray(x,dtype=np.float32)
            if x.ndim != 2 or x.shape[0] == 0:
                raise ValueError("Faylka codka wax cod ah kuma jiro.")
            if x.shape[1] > 2:
                x=x[:,:2]
            if not np.isfinite(x).all():
                x=np.nan_to_num(x,nan=0.0,posinf=0.0,neginf=0.0)
            return np.ascontiguousarray(x),int(sr)
        except Exception as e:
            errors.append("SoundFile: "+str(e))
    try:
        import miniaudio
        decoded=miniaudio.decode_file(path,output_format=miniaudio.SampleFormat.FLOAT32,nchannels=2)
        x=np.asarray(decoded.samples,dtype=np.float32).reshape(-1,int(decoded.nchannels))
        if x.size == 0 or int(decoded.sample_rate) <= 0:
            raise ValueError("Faylka codka waa madhan yahay ama xogtiisu sax ma aha.")
        if not np.isfinite(x).all():
            x=np.nan_to_num(x,nan=0.0,posinf=0.0,neginf=0.0)
        return np.ascontiguousarray(x),int(decoded.sample_rate)
    except Exception as e:
        errors.append("Miniaudio: "+str(e))
    raise RuntimeError("Faylkan lama akhrin karin. Isku day WAV, MP3, FLAC ama OGG sax ah. Faahfaahin: "+" | ".join(errors))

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
    if mode=="AI speech noise removal":
        cleaned=ai_denoise(x,sr,max(1,level*100))
        return ((1.0-level)*x+level*cleaned).astype(np.float32)
    if mode=="Noise removal":
        cleaned=denoise(hp(x,sr,100),sr,.35+level*2.8)
        return ((1.0-level)*x+level*cleaned).astype(np.float32)
    if mode=="Wind removal":
        cleaned=denoise(hp(x,sr,150),sr,.4+level*2.8)
        return ((1.0-level)*x+level*cleaned).astype(np.float32)
    if mode=="Audio enhancement":
        polished=enhance(x,sr)
        return ((1.0-level)*x+level*polished).astype(np.float32)
    if mode=="Old audio restoration":
        y=denoise(x,sr,.4+level*2.8); y=hp(y,sr,55)
        for c in range(y.shape[1]):
            med=signal.medfilt(y[:,c],5)
            mask=np.abs(y[:,c]-med)>max(.035,float(np.std(y[:,c]))*5.5)
            y[mask,c]=med[mask]
        restored=enhance(y,sr)
        return ((1.0-level)*x+level*restored).astype(np.float32)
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

class DemoDialog(QDialog):
    def __init__(self,asset_base,parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tusaale codka kahor iyo kadib")
        self.setMinimumSize(760,440)
        self.current_kind=None
        encoded_path=Path(asset_base)/"assets"/"demo_voice_noisy.mp3.b64"
        if not encoded_path.exists():
            raise RuntimeError("Faylka tusaalaha codka kuma jiro rakibidda.")
        audio_path=Path(tempfile.gettempdir())/"andalus_demo_voice_noisy.mp3"
        if not audio_path.exists():
            audio_path.write_bytes(base64.b64decode(encoded_path.read_text(encoding="ascii")))
        full_audio,self.sr=load_audio(audio_path)
        self.before=np.ascontiguousarray(full_audio[:int(self.sr*15)])
        self.after=process(self.before,self.sr,"Noise removal",72)
        root=QVBoxLayout(self); root.setContentsMargins(22,20,22,18); root.setSpacing(14)
        title=QLabel("Maqal farqiga, kahor iyo kadib nadiifinta")
        title.setObjectName("mainTitle"); root.addWidget(title)
        intro=QLabel("Tusaale 15 ilbiriqsi ah. Codka asalka ah waa la ilaaliyey, kan labaadna waa isla codka kadib nadiifinta.")
        intro.setObjectName("muted"); intro.setWordWrap(True); root.addWidget(intro)
        cards=QHBoxLayout(); cards.setSpacing(14)
        self.before_button=QPushButton("▶  Dhageyso Original")
        self.after_button=QPushButton("▶  Dhageyso After Cleaning")
        for button,obj in [(self.before_button,"secondary"),(self.after_button,"success")]:
            button.setMinimumHeight(58); button.setObjectName(obj)
        self.before_button.clicked.connect(lambda:self.play_sample("before"))
        self.after_button.clicked.connect(lambda:self.play_sample("after"))
        for title_text,data,button,color in [
            ("ORIGINAL, CODKA ASALKA AH",self.before,self.before_button,"#d1a76b"),
            ("AFTER CLEANING, COD LA NADIIFIYEY",self.after,self.after_button,"#36d69a")]:
            card=QFrame(); card.setObjectName("waveCard")
            layout=QVBoxLayout(card); layout.setContentsMargins(14,14,14,14); layout.setSpacing(12)
            heading=QLabel(title_text); heading.setObjectName("waveTitle"); layout.addWidget(heading)
            wave=Wave(color); wave.setMinimumHeight(112); wave.set_data(data); layout.addWidget(wave)
            duration=QLabel("15 ilbiriqsi"); duration.setObjectName("muted"); layout.addWidget(duration)
            layout.addWidget(button)
            cards.addWidget(card,1)
        root.addLayout(cards,1)
        self.status=QLabel("Dhageyso Original marka hore, kadib isbarbar dhig codka la nadiifiyey.")
        self.status.setObjectName("status"); self.status.setWordWrap(True); root.addWidget(self.status)
        close=QPushButton("Xir"); close.clicked.connect(self.accept); root.addWidget(close)
        self.timer=QTimer(self); self.timer.setInterval(150); self.timer.timeout.connect(self.check_sample_playback)
    def play_sample(self,kind):
        try:
            if self.current_kind==kind:
                sd.stop(); self.reset_buttons(); self.status.setText("Dhageysiga waa la joojiyey."); return
            sd.stop()
            data=self.before if kind=="before" else self.after
            sd.play(np.asarray(data,dtype=np.float32),self.sr,blocking=False)
            self.current_kind=kind
            self.before_button.setText("■  Jooji" if kind=="before" else "▶  Dhageyso Original")
            self.after_button.setText("■  Jooji" if kind=="after" else "▶  Dhageyso After Cleaning")
            self.status.setText("Original, codkii asalka ahaa ayaa socda." if kind=="before" else "After Cleaning, codkii la nadiifiyey ayaa socda.")
            self.timer.start()
        except Exception as e:
            self.reset_buttons()
            QMessageBox.warning(self,"Cilad dhageysi","Tusaalaha codka lama ciyaari karin. Hubi qalabka codka ee Windows. "+str(e))
    def check_sample_playback(self):
        try:
            stream=sd.get_stream()
            if stream is None or not stream.active: self.reset_buttons()
        except Exception: self.reset_buttons()
    def reset_buttons(self):
        self.timer.stop(); self.current_kind=None
        self.before_button.setText("▶  Dhageyso Original")
        self.after_button.setText("▶  Dhageyso After Cleaning")
    def closeEvent(self,event):
        try: sd.stop()
        except Exception: pass
        self.reset_buttons(); event.accept()

class App(QMainWindow):
    MODES=[
        ("Nadiifi Codka","AI speech noise removal","AI ayaa codka hadalka ka saaraya buuqa gadaasha."),
        ("Ka saar buuqa","Noise removal","Yaree buuqa joogtada ah ee gadaasha codka."),
        ("Ka saar dabaysha","Wind removal","Yaree guuxa dabaysha ee makarafoonka."),
        ("Hagaaji tayada codka","Audio enhancement","Hagaaji caddaynta iyo dheellitirka codka."),
        ("Dib u soo celi cod duug ah","Old audio restoration","Nadiifi guuxa iyo dildilaaca duubista duugga ah."),
        ("Kala saar codka iyo muusigga","Vocal / music separation","Kala saar codka qofka iyo muusigga.")
    ]
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Andalus Audio Cleaning")
        self.asset_base=Path(getattr(sys,"_MEIPASS",Path(__file__).parent))
        if not (self.asset_base/"assets"/"demo_voice_noisy.mp3.b64").exists(): self.asset_base=Path(sys.executable).parent if getattr(sys,"frozen",False) else Path(__file__).parent
        self.resize(1500,900); self.setMinimumSize(1280,820)
        self.x=None; self.cleaned=None; self.sr=44100; self.job=None; self.load_job=None; self.instrumental_path=None; self.path=None; self.dark=True
        self.play_stream=None; self.play_buffer=None; self.play_pos=0; self.play_rate=0; self.play_position_ref=None; self.play_btn=None; self.play_timer=QTimer(self); self.play_timer.setInterval(150); self.play_timer.timeout.connect(self.check_playback)
        self.ui()
    def ui(self):
        self.apply_theme()
        root=QWidget(); self.setCentralWidget(root)
        outer=QHBoxLayout(root); outer.setContentsMargins(18,18,18,18); outer.setSpacing(16)
        side=QFrame(); side.setObjectName("sidebar"); side.setFixedWidth(220)
        sv=QVBoxLayout(side); sv.setContentsMargins(12,12,12,12); sv.setSpacing(7)
        logo=QLabel(); logo.setAlignment(Qt.AlignmentFlag.AlignCenter); logo.setObjectName("logo"); logo.setMaximumHeight(76); logo_path=self.asset_base/"assets"/"andalus.ico"; logo.setPixmap(QIcon(str(logo_path)).pixmap(68,68) if logo_path.exists() else QIcon().pixmap(68,68)); sv.addWidget(logo)
        brand=QLabel("<b>Andalus</b><br><span style='color:#36d69a'>Audio Cleaning</span>"); brand.setAlignment(Qt.AlignmentFlag.AlignCenter); brand.setObjectName("brand"); brand.setMaximumHeight(76); sv.addWidget(brand)
        tag=QLabel("Nadiifinta Codkaaga Si Xirfad Leh"); tag.setAlignment(Qt.AlignmentFlag.AlignCenter); tag.setWordWrap(True); tag.setObjectName("sideTag"); tag.setMaximumHeight(54); sv.addWidget(tag)
        sv.addWidget(self.feature("Ka saar buuqa")); sv.addWidget(self.feature("Ka saar dabaysha")); sv.addWidget(self.feature("Hagaaji tayada codka")); sv.addWidget(self.feature("Kala saar codka iyo muusigga")); sv.addWidget(self.feature("Soo celi cod duug ah"))
        sv.addStretch()
        slogan=QLabel("⚡  Fudud - Degdeg & Tayo"); slogan.setObjectName("slogan"); slogan.setAlignment(Qt.AlignmentFlag.AlignCenter); sv.addWidget(slogan)
        privacy=QLabel("Si fudud u hagaaji codkaaga kala duwan."); privacy.setObjectName("small"); privacy.setWordWrap(True); privacy.setAlignment(Qt.AlignmentFlag.AlignCenter); sv.addWidget(privacy)
        outer.addWidget(side)
        main=QWidget(); mv=QVBoxLayout(main); mv.setContentsMargins(0,0,0,0); mv.setSpacing(10)
        header=QHBoxLayout(); titles=QVBoxLayout()
        title=QLabel("Andalus Audio Cleaning"); title.setObjectName("mainTitle")
        sub=QLabel("Madasha nadiifinta iyo hagaajinta codka"); sub.setObjectName("muted")
        titles.addWidget(title); titles.addWidget(sub); header.addLayout(titles); header.addStretch()
        self.theme_btn=QPushButton("☀"); self.theme_btn.setFixedSize(46,42); self.theme_btn.setToolTip("Beddel muuqaalka iftiinka iyo mugdiga"); self.theme_btn.setObjectName("themeButton"); self.theme_btn.clicked.connect(self.toggle_theme); header.addWidget(self.theme_btn); mv.addLayout(header)
        upload=QFrame(); upload.setObjectName("upload"); uv=QHBoxLayout(upload); uv.setContentsMargins(14,9,14,9)
        fc=QVBoxLayout(); self.file=QLabel("Dooro faylka codka aad rabto in la nadiifiyo"); self.file.setObjectName("uploadTitle")
        self.file_detail=QLabel("Noocyada: WAV, FLAC, OGG iyo MP3"); self.file_detail.setObjectName("muted")
        fc.addWidget(self.file); fc.addWidget(self.file_detail); uv.addLayout(fc); uv.addStretch()
        self.open_btn=QPushButton("📁  Soo gali codka"); self.open_btn.setObjectName("primary"); self.open_btn.clicked.connect(self.open); uv.addWidget(self.open_btn)
        self.demo_btn=QPushButton("▶  Dhageyso tusaale"); self.demo_btn.setObjectName("secondary"); self.demo_btn.clicked.connect(self.show_demo); uv.addWidget(self.demo_btn); mv.addWidget(upload)
        panel=QFrame(); panel.setObjectName("panel"); pv=QVBoxLayout(panel); pv.setContentsMargins(14,12,14,12); pv.setSpacing(10)
        label=QLabel("⚙  Dooro hawsha aad rabto"); label.setObjectName("sectionTitle"); pv.addWidget(label)
        options_row=QHBoxLayout(); options_row.setSpacing(8); self.mode_buttons=[]
        display_names=[
            "Nadiifi Codka",
            "Ka saar Buuqa",
            "Ka saar Dabaysha",
            "Hagaaji Tayada Codka",
            "Soo celi Cod Duug ah",
            "Kala saar Codka iyo Muusiga"
        ]
        for i,(name,mode,desc) in enumerate(self.MODES):
            tile=QFrame(); tile.setObjectName("modeTile"); tile.setMinimumHeight(82)
            tile_layout=QVBoxLayout(tile); tile_layout.setContentsMargins(5,6,5,6); tile_layout.setSpacing(0)
            b=QPushButton(display_names[i]); b.setObjectName("modeButtonLast" if i==5 else "modeButton"); b.setCheckable(True); b.setMinimumHeight(66); b.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
            b.clicked.connect(lambda checked=False,n=i:self.choose_mode(n))
            tile_layout.addWidget(b,1)
            options_row.addWidget(tile,1)
            self.mode_buttons.append(b)
        pv.addLayout(options_row); panel.setMinimumHeight(125); self.mode_index=1; self.mode_buttons[1].setChecked(True)
        mv.addWidget(panel)
        sr=QHBoxLayout(); st=QLabel("Heerka nadiifinta:"); st.setObjectName("sectionTitle"); sr.addWidget(st)
        self.strength=QSlider(Qt.Orientation.Horizontal); self.strength.setRange(0,100); self.strength.setValue(50); self.strength.setMinimumHeight(58); self.strength.setTracking(True); self.strength.valueChanged.connect(self.update_strength); sr.setContentsMargins(2,10,2,10); sr.setSpacing(12); sr.addWidget(self.strength,1)
        self.percent=QLabel("50%"); self.percent.setObjectName("percent"); self.percent.setMinimumSize(76,54); self.percent.setAlignment(Qt.AlignmentFlag.AlignCenter); sr.addWidget(self.percent); mv.addLayout(sr)
        self.hint=QLabel("Heerka 50% waa bilow. Waxaad beddeli kartaa inta buuqa laga saarayo."); self.hint.setObjectName("muted"); self.hint.setWordWrap(True); mv.addWidget(self.hint)
        waves=QGridLayout(); waves.setSpacing(10); waves.addWidget(self.wave_card("CODKA ASALKA AH","blue"),0,0); waves.addWidget(self.wave_card("CODKA LA NADIIFIYEY","green"),0,1); mv.addLayout(waves,1)
        actions=QHBoxLayout(); actions.addStretch()
        self.run_btn=QPushButton("✦  Bilow nadiifinta"); self.run_btn.setObjectName("success"); self.run_btn.clicked.connect(self.start); actions.addWidget(self.run_btn)
        self.export_btn=QPushButton("La dag codkaaga"); self.export_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_ArrowDown)); self.export_btn.setObjectName("secondary"); self.export_btn.clicked.connect(self.export); actions.addWidget(self.export_btn)
        self.export_instrumental_btn=QPushButton("Kaydi muusigga"); self.export_instrumental_btn.setObjectName("secondary"); self.export_instrumental_btn.clicked.connect(self.export_instrumental); self.export_instrumental_btn.setEnabled(False); actions.addWidget(self.export_instrumental_btn); actions.addStretch(); mv.addLayout(actions)
        foot=QHBoxLayout(); self.status=QLabel("Diyaar ayaan u ahay in aan codkaaga nadiifiyo."); self.status.setObjectName("status"); foot.addWidget(self.status); foot.addStretch()
        local=QLabel("©  Xuquuqda waa Andalus Radio"); local.setObjectName("muted"); foot.addWidget(local); mv.addLayout(foot)
        outer.addWidget(main,1); self.update_strength()
    def show_demo(self):
        self.stop_playback()
        try:
            dialog=DemoDialog(self.asset_base,self)
            dialog.exec()
        except Exception as e:
            QMessageBox.warning(self,"Tusaalaha codka lama diyaarin karin",str(e))
    def feature(self,text):
        w=QWidget(); h=QHBoxLayout(w); h.setContentsMargins(0,5,0,5)
        tick=QLabel("✓"); tick.setObjectName("check"); lab=QLabel(text); lab.setObjectName("feature")
        h.addWidget(tick); h.addWidget(lab); h.addStretch(); return w
    def wave_card(self,title,kind):
        card=QFrame(); card.setObjectName("waveCard"); v=QVBoxLayout(card); v.setContentsMargins(12,10,12,10)
        lab=QLabel(title); lab.setObjectName("waveTitle"); v.addWidget(lab)
        wave=Wave("#42bfe9" if kind=="blue" else "#38dc72"); wave.setMinimumHeight(68); wave.setMaximumHeight(76); v.addWidget(wave)
        play=QPushButton("▶  Daar codka"); play.setObjectName("playButton"); play.clicked.connect(lambda checked=False,k=kind:self.toggle_play(k)); v.addWidget(play)
        if kind=="blue": self.original_play_btn=play
        else: self.cleaned_play_btn=play
        if kind=="blue": self.wa=wave
        else: self.wc=wave
        return card
    def apply_theme(self):
        if self.dark: bg="#06130d"; panel="#0d2117"; side="#081b12"; fg="#eafff1"; muted="#a4c4af"; border="#204b34"
        else: bg="#eef7f0"; panel="#ffffff"; side="#e0eee4"; fg="#173323"; muted="#587261"; border="#c4d8ca"
        self.setStyleSheet(f"""
        QWidget{{background:{bg};color:{fg};font-family:'Segoe UI';font-size:13px}}
        QFrame#sidebar{{background:{side};border:1px solid {border};border-radius:18px}}
        QFrame#panel,QFrame#waveCard{{background:{panel};border:1px solid {border};border-radius:13px}}
        QFrame#upload{{background:{panel};border:1px dashed #4d85b9;border-radius:13px}}
        QLabel#logo{{font-size:42px;padding:2px}} QLabel#brand{{font-size:22px;font-weight:800}}
        QLabel#sideTag{{font-size:14px;font-weight:700;margin:4px 0}}
        QLabel#feature{{font-size:12px;font-weight:600}}\n        QFrame#modeTile{{background:{panel};border:1px solid {border};border-radius:10px;min-width:0}}\n         QLabel#check{{color:#39dc72;font-size:21px;font-weight:900}}
        QLabel#slogan{{background:#087c48;color:white;padding:8px;border-radius:16px;font-weight:800}}
        QLabel#small{{color:{muted};font-size:11px}} QLabel#mainTitle{{font-size:25px;font-weight:800}}
        QLabel#uploadTitle{{font-size:16px;font-weight:700}} QLabel#sectionTitle{{font-size:15px;font-weight:800}}
        QLabel#waveTitle{{font-size:13px;font-weight:800}} QLabel#muted{{color:{muted};font-size:12px}}
        QLabel#percent{{background:{panel};border:1px solid {border};border-radius:8px;padding:8px 12px;font-size:16px;font-weight:800}}
        QLabel#status{{color:#36d69a;font-weight:700;padding:5px 0}}
        QPushButton{{background:{panel};border:1px solid {border};border-radius:9px;padding:10px 13px;font-weight:700}}
        QPushButton:hover{{border:1px solid #36d69a}}
        QPushButton#primary{{background:#087c48;color:white;border:0;padding:13px 22px}}
        QPushButton#success{{background:#079b50;color:white;border:0;padding:13px 24px}}
        QPushButton#secondary{{background:{panel};padding:13px 22px}}
        QPushButton#themeButton{{background:{panel};padding:9px 14px}}
        QPushButton#modeButton{{min-height:66px;padding:7px 3px;font-size:11px;text-align:center;white-space:pre-wrap}}
        QPushButton#modeButtonLast{{min-height:66px;padding:5px 2px;font-size:9px;text-align:center;white-space:nowrap}}
        QPushButton#modeButton:checked{{background:#087c48;color:white;border:2px solid #36d69a}}
        QPushButton#playButton{{padding:8px 12px;min-height:34px}}
        QSlider{{min-height:58px;padding:10px 0}} QSlider::groove:horizontal{{height:8px;background:{border};border-radius:4px}}
        QSlider::handle:horizontal{{background:#eaf6ff;width:22px;height:22px;margin:-10px 0;border-radius:11px;border:2px solid #159b62}}
        """)
        if hasattr(self,"theme_btn"): self.theme_btn.setText("☀" if self.dark else "☾")
    def toggle_theme(self):
        self.dark=not self.dark; self.apply_theme(); self.wa.update(); self.wc.update()
    def choose_mode(self,i):
        self.mode_index=i
        for n,b in enumerate(self.mode_buttons): b.setChecked(n==i)
        self.update_strength()
    def update_strength(self,*args):
        n=self.strength.value(); self.percent.setText(f"{n}%")
        if self.MODES[self.mode_index][1]=="Vocal / music separation":
            self.hint.setText("Kala saarista waxaa maamula AI-ga. Heerkan ma beddelo awoodda kala saarista.")
        elif self.MODES[self.mode_index][1]=="Audio enhancement":
            self.hint.setText("Heerkan ayaa go'aamiya inta hagaajin ah ee lagu darayo codka asalka ah.")
        else: self.hint.setText(f"Heerka hadda: {n}%. Kordhi si buuq badan loo yareeyo, ama yaree si codka asalka ahi u badbaado.")
    def open(self):
        path,_=QFileDialog.getOpenFileName(self,"Soo gali codka","","Faylasha codka (*.wav *.flac *.ogg *.mp3)")
        if not path or (self.load_job and self.load_job.isRunning()): return
        self.open_btn.setEnabled(False); self.file.setText("Faylka waa la furayaa..."); self.status.setText("Faylka codka ayaa la akhrinayaa. Fadlan sug.")
        self.load_job=AudioLoadJob(path); self.load_job.success.connect(self.loaded_audio); self.load_job.error.connect(self.load_failed); self.load_job.start()
    def loaded_audio(self,x,sr,path):
        self.stop_playback()
        self.x=x; self.sr=sr; self.cleaned=None; self.path=path; self.instrumental_path=None
        self.wa.set_data(x); self.wc.set_data(None); self.file.setText(Path(path).name)
        self.file_detail.setText(f"Faylku waa diyaar  •  {sr:,} Hz  •  {len(x)/sr:.1f} ilbiriqsi  •  {x.shape[1]} kanaal")
        self.status.setText("Codka waa la furay. Hadda dooro hawsha aad rabto.")
        self.open_btn.setEnabled(True); self.export_instrumental_btn.setEnabled(False)
    def load_failed(self,msg):
        self.file.setText("Faylka lama furi karin."); self.status.setText("Dooro fayl kale."); self.open_btn.setEnabled(True)
        QMessageBox.critical(self,"Furitaanka faylka wuu fashilmay",msg)
    def start(self):
        if self.x is None: QMessageBox.information(self,"Fayl ma jiro","Marka hore dooro faylka codka."); return
        if self.job and self.job.isRunning(): return
        mode=self.MODES[self.mode_index][1]; self.run_btn.setEnabled(False); self.status.setText("Codka waa la nadiifinayaa. Fadlan sug...")
        self.job=Job(self.x.copy(),self.sr,mode,self.strength.value()); self.job.success.connect(self.finished); self.job.error.connect(self.failed); self.job.start()
    def finished(self,result,mode):
        self.stop_playback()
        if mode=="Vocal / music separation":
            self.cleaned,self.instrumental_path=result; self.export_instrumental_btn.setEnabled(True)
            self.status.setText("Kala saaristii way dhammaatay. Codka iyo muusigga waa diyaar.")
        else:
            self.cleaned=result; self.instrumental_path=None; self.export_instrumental_btn.setEnabled(False)
            self.status.setText("Tani waa natiijada codka la hagaajiyey")
        self.wc.set_data(self.cleaned); self.run_btn.setEnabled(True)
    def failed(self,msg):
        self.status.setText("Nadiifinta codka way fashilantay."); self.run_btn.setEnabled(True)
        QMessageBox.warning(self,"Cilad ayaa dhacday",msg)
    def stop_playback(self):
        self.play_timer.stop()
        stream=self.play_stream
        self.play_stream=None
        if stream is not None:
            try: stream.stop()
            except Exception: pass
            try: stream.close()
            except Exception: pass
        if self.play_btn is not None:
            self.play_btn.setText("▶  Daar codka")
        self.play_btn=None
        self.play_buffer=None
        self.play_position_ref=None
        self.play_pos=0
        self.play_rate=0
    def check_playback(self):
        stream=self.play_stream
        if stream is not None and not stream.active:
            try: stream.close()
            except Exception: pass
            self.play_stream=None
            self.play_timer.stop()
            self.play_buffer=None
            self.play_position_ref=None
            self.play_pos=0
            self.play_rate=0
            if self.play_btn is not None:
                self.play_btn.setText("▶  Daar codka")
            self.play_btn=None
    def toggle_play(self,kind):
        button=self.original_play_btn if kind=="blue" else self.cleaned_play_btn
        data=self.x if kind=="blue" else self.cleaned
        if data is None:
            QMessageBox.information(self,"Cod diyaar ma aha","Marka hore soo geli codka. Natiijada la hagaajiyeyna samee nadiifinta.")
            return
        if self.play_btn is button and self.play_stream is not None and self.play_stream.active:
            stream=self.play_stream
            self.play_stream=None
            try: stream.stop()
            except Exception: pass
            try: stream.close()
            except Exception: pass
            if self.play_position_ref is not None:
                self.play_pos=int(self.play_position_ref[0])
            self.play_timer.stop()
            button.setText("▶  Sii wad")
            self.status.setText("Dhageysiga waa la hakiyey. Riix Sii wad si aad u sii maqasho.")
            return
        if self.play_stream is not None or (self.play_btn is not None and self.play_btn is not button):
            self.stop_playback()
        if self.play_buffer is None or self.play_btn is not button:
            self.play_buffer=np.asarray(data,dtype=np.float32)
            self.play_pos=0
            self.play_rate=int(self.sr)
        buffer=self.play_buffer
        position=[max(0,min(int(self.play_pos),len(buffer)))]
        self.play_position_ref=position
        self.play_btn=button
        try:
            try:
                device=sd.query_devices(kind="output")
                device_rate=int(device["default_samplerate"])
            except Exception as device_error:
                raise RuntimeError("Kombiyuutarka lagama helin qalab cod-bixin ah. Hubi sameecadaha ama headphones-ka. "+str(device_error))
            playback_rate=int(self.play_rate or self.sr)
            try:
                sd.check_output_settings(device=None,channels=int(buffer.shape[1]),dtype="float32",samplerate=playback_rate)
            except Exception:
                from scipy.signal import resample_poly
                from math import gcd
                g=gcd(playback_rate,device_rate)
                buffer=np.ascontiguousarray(resample_poly(buffer,device_rate//g,playback_rate//g,axis=0).astype(np.float32))
                self.play_buffer=buffer
                position[0]=0
                self.play_pos=0
                playback_rate=device_rate
                self.play_rate=device_rate
                sd.check_output_settings(device=None,channels=int(buffer.shape[1]),dtype="float32",samplerate=playback_rate)
            def callback(outdata,frames,time_info,status):
                start=position[0]
                end=min(start+frames,len(buffer))
                count=end-start
                outdata.fill(0)
                if count:
                    outdata[:count]=buffer[start:end]
                position[0]=end
                if end>=len(buffer):
                    raise sd.CallbackStop
            self.play_stream=sd.OutputStream(samplerate=playback_rate,channels=int(buffer.shape[1]),dtype="float32",callback=callback)
            self.play_stream.start()
            button.setText("⏸  Hakad geli")
            self.status.setText("Tani waa natiijada codka la hagaajiyey" if kind=="green" else "Codka asalka ah ayaa la ciyaarayaa")
            self.play_timer.start()
        except Exception as e:
            self.stop_playback()
            QMessageBox.warning(self,"Cilad dhageysi","Codka lama ciyaari karin. Hubi qalabka codka ee Windows, kadib mar kale isku day. Faahfaahin: "+str(e))
    def export(self):
        if self.cleaned is None: QMessageBox.information(self,"Wax la kaydinayo ma jiro","Marka hore nadiifi codka."); return
        name=Path(self.path or "cod").stem+"_la_nadiifiyey.wav"
        path,_=QFileDialog.getSaveFileName(self,"Kaydi codka la nadiifiyey",name,"Faylka WAV (*.wav)")
        if path:
            if not path.lower().endswith(".wav"): path+=".wav"
            try:
                peak=float(np.max(np.abs(self.cleaned))); y=self.cleaned*(.999/peak) if peak>.999 else self.cleaned
                sf.write(path,y,self.sr,subtype="PCM_24"); QMessageBox.information(self,"Kaydintu way guulaysatay","Codka waxaa lagu kaydiyey:\\n"+path)
            except Exception as e: QMessageBox.critical(self,"Kaydintu way fashilantay",str(e))
    def export_instrumental(self):
        if not self.instrumental_path or not Path(self.instrumental_path).exists():
            QMessageBox.information(self,"Muusig ma jiro","Marka hore kala saar codka iyo muusigga."); return
        path,_=QFileDialog.getSaveFileName(self,"Kaydi muusigga","Muusig_keliya.wav","Faylka WAV (*.wav)")
        if path:
            if not path.lower().endswith(".wav"): path+=".wav"
            try:
                import shutil; shutil.copy2(self.instrumental_path,path)
                QMessageBox.information(self,"Kaydintu way guulaysatay","Muusigga waxaa lagu kaydiyey:\\n"+path)
            except Exception as e: QMessageBox.critical(self,"Kaydintu way fashilantay",str(e))
    def closeEvent(self,event):
        self.stop_playback()
        sd.stop()
        if self.job and self.job.isRunning(): self.job.wait(1500)
        if self.load_job and self.load_job.isRunning(): self.load_job.wait(1500)
        event.accept()

if __name__=="__main__":
    app=QApplication(sys.argv); app.setApplicationName("Andalus Audio Cleaning")
    base=Path(getattr(sys,"_MEIPASS",Path(sys.executable).parent if getattr(sys,"frozen",False) else Path(__file__).parent))
    icon_path=base/"assets"/"andalus.ico"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    win=App(); win.show(); sys.exit(app.exec())
