Optimal | Windows source
Run python Optimal.py with Python 3.12, tkinter, Pillow, numpy, opencv-python-headless and tkinterdnd2 installed. Keep portraits.npz and buildstats.npz next to Optimal.py. Put ffprobe and ffmpeg on PATH. Both catalogs are included in Optimal.exe.
Drop a single video onto the window or executable. It scans up to 120 seconds automatically. For a later segment, change the start and end fields and click Analyze video.
When visible, a stable attack speed reading on the standard 16:9 player HUD takes priority. Otherwise Optimal matches the portrait, reads level, recognizes six inventory slots, reads Legend Alacrity from the rune panel and looks for Hail of Blades on the buff bar. Hit intervals are never used to derive speed. Use Fine-tune to select the optional 10% shard, clear the speed field and rescan. You can also manually edit base speed and timed changes before recalculating.
Attack speed = base + ratio x (level growth + flat item bonuses + Alacrity + shard + active Hail of Blades). Bonuses are fractions. The growth multiplier is (level - 1) x (0.7025 + 0.0175 x (level - 1)). Nominal cap 3 except during Hail of Blades. Melee/ranged inferred from base range. Assumes standard champions, not form changes, special attack speed rules, abilities, conditional item passives or unseen effects. Unknown rune bonuses are assumed zero. A visible icon may not always mean an active buff. Test on real proc footage before relying on Hail of Blades.
Data sources
Riot Data Dragon 16.24.1 for portrait and inventory references, base stats, item bonuses and rune icons. https://developer.riotgames.com/docs/lol
Meraki Analytics for attack speed ratios where available, otherwise base speed. https://cdn.merakianalytics.com/riot/lol/resources/latest/en-US/champions.json
https://wiki.leagueoflegends.com/en-us/Hail_of_Blades
https://wiki.leagueoflegends.com/en-us/Champion_statistic

Fiora E (Bladework)
Automatic detection uses a learned E rank and a transition to cooldown or a matching buff icon. Purple marks indicate cast times. The expected first impact follows a windup after the reset. The speed bonus is added using Fiora's ratio and the two charges are simulated separately for observed hits and the ideal plan. Expiration is approximated from impacts, so near-boundary results need review. Timed attack speed entries should exclude E. Standard HUD scale and a visible cast transition are expected. Starting in the middle of a buff, overlapping effects, HUD changes and cancelled attacks can cause errors.
In Tools, correct cast times as seconds=rank and select Apply edits. Clearing the field removes suspected casts. Rescanning restores automatic detections. Use the previous and next hit buttons, longest delay jump, selected interval loop and text report export for review.
References
https://wiki.leagueoflegends.com/en-us/Fiora
https://ddragon.leagueoflegends.com/cdn/16.24.1/data/en_US/champion/Fiora.json

Combat review tools
Click the Actual or Model lane to jump to an impact. The dot lane seeks to nearby resets, vital appearances, possible cancellations and delays. Model timing on the overlay prioritizes a one-hit replacement where feasible. The report also lists the earliest schedule. The prediction assumes the same enemy path and camera. Only the original player motion is shown.
Events & damage shows visual evidence per hit. Enter an expected post-mitigation damage amount to estimate incremental damage. Automatic health bar losses also include healing, minions and overlapping abilities. A cue score out of four measures available evidence, not a calibrated probability.
A possible cancel requires a windup-like motion trace, a move cue, range, readiness and no impact. Status detection looks for persistent English labels above the player including stun, knockup, fear and disarm. Advanced mode excludes those sampled windows as unavailable for intentional damaging hits. Status icons alone, short effects, localized text, missing bars and unusual fonts may be missed. Visual evidence cannot prove order issuance. Gold Fiora vital templates were calibrated with this clip. Marker segments can be split by occlusion. Direction indicates the screen side, not a confirmed proc. Other skins may not match.
VOD / Link scans the recording for nearby champions with repeated bar drops. Double-click a result to open it for review. Full video processing can take time. Progress tracks analyzed fights for this session and supports optional JSON save/load. History contains clip filenames and range times. Cooldown transitions are experimental reset candidates for Jax W, Darius W, Nasus Q and Camille Q. Check the reset times in Fine-tune before relying on them. An ability cooldown may not coincide with the cast, especially for recasts.

## Local pathfinding and movement speed

Each walk step aims for the next recorded position using at most the camera-corrected movement budget. Optimal checks a straight segment and shorter or rotated alternatives against moving discs, then chooses the feasible endpoint closest to the goal. If all options fail it waits. It allows separation from overlapping detections. Q movement bypasses unit steering.

The default combined clearance is 70 estimated game units scaled against attack reach. The report repeats full walking at 55 and 85 units and with collision disabled. These are sensitivity checks. A step count measures course adjustments, not distinct collisions. The model uses the tracked enemy and up to twelve nearby red or blue narrow bars per frame. Nearest positions estimate minion movement. Occlusion, camera errors, low health, zoom and bar offsets can hide units or introduce false obstacles. This is local steering without a global map or knowledge of walls.

A disappearing directional marker near an attack or Q with a matching side suggests a vital hit. The candidate can trigger it earlier or lose it. The model reads R pips when available and defaults to rank zero. It approximates [Fiora's passive](https://wiki.leagueoflegends.com/en-us/Fiora) with a 20/30/40/50% boost decaying linearly over 1.85 seconds. Only the most recent inferred proc applies. Recorded movement already reflects speed effects, so each step uses the ratio of simulated to recorded multipliers. Identical proc histories leave the budget unchanged. The estimate omits speed caps, other changing buffs and newly spawned marks that were never visible.

## Evidence checks in v1.2

The clock reader samples four digit shapes near the standard top-right game clock. Two readings support a clock value. Backward motion, excess drift and large forward skips invalidate a combined automatic score. Missing clock evidence permits analysis, so the absence of a warning cannot establish continuity. Suggested spans are review aids.

A failed portrait match can fall back to three consistent E slot readings above 0.80 correlation. This supports two approximate HUD layouts. The overhead level detector uses the green player bar as an anchor. A masked item still requires manual speed if the HUD speed is unavailable.

When the timing ceiling exceeds the observed count, the report checks for rejected damage flashes more than 350 ms from accepted attacks that have supporting digit or health evidence. These may be abilities, minion damage, incorrect attack speed or real autos. They are flagged for review without automatically adding hits.
## Whole-recording review

The first pass looks for nearby champion bars and changes in health at roughly three samples per second. It checks the level plaque, excludes large shop panels and keeps a short history for burst damage where the opponent appears late. Two damage observations or one substantial health drop can trigger a candidate. Events up to five seconds apart are grouped with up to 2.5 seconds of padding. Repeated game-clock readings can split a group. A long continuous exchange may be broken into multiple rows.

A second pass checks each interval at roughly twenty samples per second with at most two simultaneous workers. When an item is covered, the analyzer looks within eight seconds for at least five consistent readings with a matching inventory layout. If that fails, a Fiora review may list hypothetical item bonuses and damage cues. Gaps over four seconds between hits or insufficient movement evidence can leave an estimate unset. This is a review tool. A missing result does not imply perfect play.

Batch JSON includes start and end in recording seconds, status, champion, hit candidates, potential extra hits and the text report. Some rows include a speed source or unclassified damage cues. Imported files contain video only. The app does not send clips or analysis reports to a third party for scoring.
