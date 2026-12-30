$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    python -m unittest -v test_optimal
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
    $icon = (Resolve-Path optimal.ico).Path
    $db = (Resolve-Path portraits.npz).Path
    $stats = (Resolve-Path buildstats.npz).Path
    python -m PyInstaller --noconfirm --onefile --windowed --collect-all tkinterdnd2 --collect-submodules yt_dlp.extractor.youtube --hidden-import yt_dlp.extractor.twitch --copy-metadata yt-dlp --add-data "$db;." --add-data "$stats;." --icon $icon Optimal.py
    if ($LASTEXITCODE -ne 0) { throw 'Build failed.' }
    Get-FileHash dist/Optimal.exe -Algorithm SHA256
} finally {
    Pop-Location
}
