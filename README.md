# Optimal

Optimal is a Windows desktop app for reviewing basic attacks in recorded League of Legends fights. It compares hit timing against a possible faster sequence, then checks how stopping to attack would affect Fiora's route to visible vitals. All video analysis runs locally.

## Get started

1. Download **Optimal.exe** from [Releases](https://github.com/JustSad42/Optimal/releases/latest). The Windows x64 build is unsigned.
2. Install [FFmpeg](https://ffmpeg.org/download.html) with both **ffmpeg** and **ffprobe** on PATH. Open a new terminal and check both commands with the -version flag.
3. Drop a gameplay recording onto Optimal. Start with a short, 16:9 clip at normal playback speed, with an English HUD and a single opponent. The first scan covers up to 120 seconds.
4. Check the champion, attack speed, hit timestamps and spell detections. Use Fine-tune and Tools to correct them before exporting.
5. Click Actual or Model to seek. Events & damage shows the visual evidence. VOD / Link searches a longer recording. Progress saves or loads a history file when requested.

The preview is silent. The MP4 export includes the original audio where available. Only open trusted video files. Keep private recordings and reports out of public issues.

## Analyze a VOD

1. Click **VOD / Link**. Paste an HTTPS link to a single public YouTube video, completed Twitch broadcast or Twitch clip. Leave the link blank to use the currently open file.
2. Click **Analyze all fights**. Optimal imports a silent video, searches the whole recording and runs the analyzer on each candidate. Use **Stop** to cancel. Completed rows remain available until the window closes or a new scan starts.
3. Select a row for details. Double-click it to open the fight. Check the starting time, champion, attack speed and hits. Use **Save JSON** to export completed rows, including intervals that require manual review. Times are seconds from the beginning of the local recording.
4. **Open video folder** opens %LOCALAPPDATA%/Optimal/Videos. Imports use up to 1080p and can occupy many gigabytes. Files stay there for reuse until you remove them. Use recordings you have permission to process. Live broadcasts, playlists, private videos and login-required streams are unsupported. Platform availability can change.

The link importer uses yt-dlp and FFmpeg. The Windows build bundles yt-dlp. The source build installs it from requirements.txt. For an unattended scan with a new output filename, use either command below.

    Optimal.exe --vod "https://www.twitch.tv/videos/VIDEO_ID" review.json
    Optimal.exe --vod "C:\Videos\match.mp4" review.json

**Estimate** means a timing comparison was possible. **Review** means evidence was missing or conflicting. A dash or JSON null for extra attacks means unknown. Check the report for damage cues and assumptions. Comparisons at +0% and +30% item attack speed are hypothetical and never count as measured misses.

The scan is designed for 16:9 gameplay, a visible HUD and normal playback speed. It can miss short trades, remote damage, obscured champions and fights outside the camera. Edits, overlapping bars, the shop and target switches can produce false candidates. Reviewing the list is essential. A numerical estimate is not guaranteed for every fight.

## Read the movement test

A timing ceiling shows how many hits fit under the observed range, cooldown and status constraints. It is an estimate. A candidate is a different schedule that may require stopping to attack while the player was moving.

Optimal tracks terrain features outside the duel to estimate camera movement. It removes the walking displacement during new windups and tests how much walking replaces the removed attacks. It checks target range at attack start and compares the direction to visible vital markers near their disappearance. It uses a 45-degree half-sector and approximates the ground projection from HUD positions.

- **Mint dot** shows the projected position when Fiora walks at the surrounding speed during a freed windup.
- **Amber dot** shows half of that walking speed. The original gameplay stays visible.
- **Conditional** means the outcome depends on the walking assumption. The report also tests standing still and walking at 75% speed.
- **Unknown** means the clip lacks enough evidence. A match does not prove an input, a proc or a mistake.

The route test steers toward the recorded path around the tracked opponent and likely minions. It compares several collision distances and adjusts walking speed when inferred Fiora vital hits change. See the movement report for affected steps and estimated boosts.

Enemy movement and dash displacement stay fixed. The test lacks map geometry, hidden units, brush vision, action buffering and opponent reactions. A vital marker disappearing is not proof it was consumed. Treat possible cancellations and crowd control as review prompts.

## Build on Windows

Use Python 3.12 x64 with Tcl/Tk. From PowerShell in a virtual environment run the following.

    python -m pip install -r requirements.txt
    python -m unittest -v test_optimal
    ./build.ps1

The build script runs tests and produces dist/Optimal.exe. To run the source directly use python Optimal.py. Both .npz catalogs must stay next to the script. For a text report from a short clip, use a new output filename.

    Optimal.exe --auto fight.mp4 review.txt

See [Analysis notes](ANALYSIS.md) for reference data and detection limits. The app targets recorded video only. It has no live game integration.

## Attribution

Optimal is an independent fan project. It is not endorsed by Riot Games and does not reflect the views or opinions of Riot Games or anyone officially involved in producing or managing League of Legends. League of Legends and Riot Games are trademarks or registered trademarks of Riot Games, Inc. Game data and visual references are from Riot Games. The source and executable include offline recognition data derived from Data Dragon 16.24.1 and attack speed ratios from Meraki Analytics.

## Reviewing edited recordings

When the top-right game clock is legible, Optimal checks for jumps and pauses. If it flags a discontinuity, select one of the suggested continuous time ranges and analyze again. Some clock transitions may be missed or misread. Always check that the video plays at normal speed.

The analyzer can recognize Fiora from repeated E icon matches on default and compact HUDs. It can also use the level beside the player health bar if playback controls obscure the portrait. Review conflicting damage cues before treating a timing gap as a missed attack. The --auto command writes a diagnostic report and exits with code 2 if it cannot score the selected footage.
