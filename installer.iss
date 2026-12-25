#define AppName "Andalus Audio Cleaning"
#define AppVersion "1.3.0"
[Setup]
AppId={{A19B8B2E-1D2F-4B72-91A0-A0D105010001}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher="Andalus"
DefaultDirName={autopf}\Andalus Audio Cleaning
DefaultGroupName={#AppName}
OutputDir=installer-output
OutputBaseFilename=Andalus-Audio-Cleaning-Setup
SetupIconFile=assets\andalus.ico
UninstallDisplayIcon={app}\andalus.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64
[Files]
Source: "assets\andalus.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "dist\AndalusAudioCleaning\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{group}\Andalus Audio Cleaning"; Filename: "{app}\AndalusAudioCleaning.exe"; IconFilename: "{app}\andalus.ico"; IconIndex: 0
Name: "{autodesktop}\Andalus Audio Cleaning"; Filename: "{app}\AndalusAudioCleaning.exe"; IconFilename: "{app}\andalus.ico"; IconIndex: 0; Tasks: desktopicon
[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"
[Run]
Filename: "{app}\AndalusAudioCleaning.exe"; Description: "Launch Andalus Audio Cleaning"; Flags: postinstall nowait skipifsilent
