#define AppName "Andalus Audio Cleaning"
#define AppVersion "1.0.0"
[Setup]
AppId={{A19B8B2E-1D2F-4B72-91A0-ANDALUSAUDIO01}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher="Andalus"
DefaultDirName={autopf}\Andalus Audio Cleaning
DefaultGroupName={#AppName}
OutputDir=installer-output
OutputBaseFilename=Andalus-Audio-Cleaning-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64
[Files]
Source: "dist\AndalusAudioCleaning.exe"; DestDir: "{app}"; Flags: ignoreversion
[Icons]
Name: "{group}\Andalus Audio Cleaning"; Filename: "{app}\AndalusAudioCleaning.exe"
Name: "{autodesktop}\Andalus Audio Cleaning"; Filename: "{app}\AndalusAudioCleaning.exe"; Tasks: desktopicon
[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"
[Run]
Filename: "{app}\AndalusAudioCleaning.exe"; Description: "Launch Andalus Audio Cleaning"; Flags: postinstall nowait skipifsilent
