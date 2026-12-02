# CSI + video sync

Record WiFi CSI from an ESPectre Native board and webcam video on one PC clock, then replay them together in the browser, frame by frame.

It only sends GET requests to the board, so settings and the traffic source never change. While recording, the board pauses its motion events, and it resumes sensing when the recording stops.

## Install (Windows, once)

Needs Python 3.12+ (3.13+ recommended, because older versions read the Windows clock only every 15 ms) and the ESPectre clone at `..\espectre`. Use `--repo <path>` or the `ESPECTRE_REPO` variable if it is elsewhere.

```powershell
cd D:\Murad\Job\ESPectre\csi_video_sync
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Record

```powershell
python record.py --target <BOARD_IP> --camera 0 --duration 300 --out sessions/
```

In the preview window, press **S** to start and **Q** to stop. `--duration` counts from S. Other options: `--width`, `--height`, `--fps`, `--autostart`.

The status box shows elapsed time, CSI frames per second, occupancy, video fps, and drops. During recording, occupancy is computed on the PC, because the board's own `csi_occupancy` reads 0 during a `/csi` session.

If the PC or program crashes, finish the session with:

```powershell
python record.py --recover sessions\<folder>
```

## Replay

```powershell
python player.py sessions\<folder>
```

This opens http://localhost:8000 (use `--port` to change it). Chrome or Edge is recommended.

| Key | Action |
| --- | --- |
| Space | Play or pause |
| Left / Right | Step one video frame |
| Shift+Left / Shift+Right | Step one CSI frame |

Use the timeline to jump anywhere. Offset changes save to `session.json` automatically.

## Frequency mode

The **Time / Frequency** buttons next to Play switch the three panels on the right. The video, timeline, frame stepping, speed, and sync offset work the same in both modes. The time panels are drawn as before. The player remembers the mode and settings for each session.

The first time you use a setting it takes a moment (about 2 s for a 10-minute recording with the defaults, and up to about 20 s for the slowest settings). Results are stored in the session's `frequency_cache` folder, so going back to a setting is instant. You can delete that folder at any time.

### Panels

- **Spectrogram**: time runs left to right, frequency runs bottom to top, and brighter means more power. The white line is the current video frame. The footer's Window selector sets how much time is shown. Grey columns are windows with too much missing data.
- **Current spectrum**: power against frequency for the single analysis window nearest the current video frame. The title gives that window's center time. The shaded areas are the bands.
- **Band power**: one line per frequency band, with the same time axis and white line as the spectrogram. A break in a line is a window with too much missing data.

A spectrum needs a full window of data around its center time, so there are none in the first and last half-window of a recording. With a 20 s window, spectra start 10 s in. The panels label these stretches. Use a shorter window to see closer to the start and end.

### Settings

| Setting | What it does |
| --- | --- |
| Window | How much data goes into each spectrum. Longer windows separate nearby frequencies better but blur quick changes. |
| Hop | Time between one spectrum and the next. Smaller values look smoother and take longer to compute. |
| Combine | **Mean** averages the power of all subcarriers and is the general view. **PCA 1** finds the strongest shared pattern across subcarriers within each window and shows that pattern's spectrum. **PCA 2** shows the next strongest pattern. **Motion variance** analyzes the Time-mode motion signal instead of the amplitudes (see below). |
| Range | The frequencies shown. It only changes the drawing. |
| Auto color, Min, Max | The dB values at the dark and bright ends of the spectrogram colors. Auto picks them from the data in the visible frequency range. |
| Resolution | The spacing between frequency bins, which is 1 / window length. |
| Sample rate | The rate of the uniform grid the CSI is resampled onto (100 Hz). The highest visible frequency is half of this. |

Use a window of at least 10 to 20 s to look at breathing. A 2 s window has bins 0.5 Hz apart, so it cannot separate 0.25 Hz from nearby frequencies. If a window is too short for a band to hold any bin, the legend says so.

Mean and PCA values are not on the same dB scale, so compare levels within one method.

### Motion variance

This option takes the same motion signal the Time-mode chart draws, using every CSI frame rather than the chart's thinned-out points. That signal is the variance of each subcarrier's normalized amplitude over 0.5 s, averaged over the subcarriers. It is then resampled and analyzed like the amplitudes, with the same window, hop, gap handling, and bands.

It shows the rhythm of how active the scene is, not the rhythm of the signal itself:

- The 0.5 s variance window strongly weakens everything above about 2 Hz, so use the 0-2 Hz or 0-5 Hz range.
- Variance squares the signal, so a slow repeating movement appears at **twice** its rate. Breathing at 0.25 Hz would appear near 0.5 Hz.
- Its dB values are in variance units and cannot be compared with Mean or PCA.

For breathing and walking, the Mean and PCA options are usually more informative.

## Presence vs empty room

The bar under the video and charts labels every 0.5 s of the session as **presence** (amber) or **no presence** (blue), and the header's **Room** badge shows the state at the current video frame. Click the bar to jump there. Hover it to see the score and each feature's value.

### What it measures

Each 0.5 s step looks at three features of the CSI amplitude, each in dB:

| Feature | What it is | What raises it |
| --- | --- | --- |
| Motion | Power between 0.5 and 10 Hz over 2 s, averaged over subcarriers | Walking, turning, moving an arm |
| Breathing | Power between 0.1 and 0.5 Hz of PCA 1 over 10 s | The chest of a still or sleeping person, about 6 to 30 breaths a minute |
| Profile | How far the mean amplitude across subcarriers is from the empty room's | A body in the room, even when it does not move, because it changes the reflections |

Calibration measures the median and spread of each feature in a stretch you say is empty. Each window's feature then becomes a z score: how many spreads it is above the empty room. The **score** is the largest z of the enabled features. The state switches to presence when the score reaches **Enter** and stays there for **Min on** seconds. It switches back when the score stays under **Exit** for **Min off** seconds. The gap between Enter and Exit and the two minimum times stop the state from flickering.

Because the whole recording is known, a change is drawn from the moment it began. A live detector would report it Min on or Min off seconds later. The breathing window is 10 s long, so changes can appear up to about 5 s early or late, and the first and last 5 s of a recording have no breathing value.

### Calibrate

You need a stretch of at least 10 s, preferably 30 to 60 s, with nobody in the room and nothing moving (doors, fans, curtains).

1. Record the empty room first, then enter. Or step to an empty part of an existing recording.
2. Open **Presence settings** under the bar. Type the empty stretch in **Empty room from / to** (session seconds), or step the video to its start and press **30 s from here**.
3. Press **Apply**. The shaded part of the bar is the calibration stretch. It must show blue.
4. Check a stretch where you know someone is present. If it shows blue, lower **Enter** (and **Exit**). If empty parts show amber, raise them or calibrate on a longer, more typical empty stretch.

The default is the first 30 s of the recording, with Enter 4, Exit 2, Min on 3 s and Min off 10 s. Settings are saved under `presence` in `session.json`. **Download CSV** gives one row per window: time, state, score, each feature in dB and each z score.

Calibrate again whenever the board, the access point or the furniture moves, because the empty room's profile changes with them.

### Command line

```powershell
python presence.py sessions\<folder>                          # settings from session.json, else the first 30 s
python presence.py sessions\<folder> --calibrate 0 60         # empty from 0 s to 60 s
python presence.py sessions\<folder> --save-calibration room.json
python presence.py sessions\<other> --calibration room.json   # reuse an empty-room baseline from the same setup
```

It prints each presence and empty stretch and writes `presence.csv` in the session folder (`--out` to change). `--enter`, `--exit`, `--min-on`, `--min-off` and `--features motion,breathing,profile` override the settings, and `--save-settings` stores them for the player.

### Limits

- A sleeping or very still person is the hard case. Their motion is near the empty room's, so detection rests on breathing and the profile. Breathing gives a small signal, and it gets weaker with distance from the line between the board and the access point and with blankets.
- Profile is sensitive to anything that changes the room: a door left open, a chair moved, a phone on the desk. Over hours it can also drift with temperature. If empty stretches turn amber long after calibration, turn Profile off or calibrate again.
- Each room, board position and access point needs its own calibration. A threshold that works in one does not transfer.
- The detector says something differs from the empty room, not that it is a person. A pet, a fan or a robot vacuum also counts as presence.

## CSI details

The **Details** button next to Time and Frequency shows what `csi.npz` holds for the CSI frame currently matched to the video, the same frame the header calls "CSI frame". The **CSI details** checkbox in the footer shows the same in a smaller panel under the video, so you can keep the charts on screen. Both follow playback, frame stepping, Shift+arrow CSI stepping, the timeline, and the sync offset. The player remembers the view and the checkbox per session.

- **Fields**: the timestamps (`csi_t_ns` is the board's capture time on the PC clock; `pc_receive_t_ns` is when the PC received it), the network delay between the two, sequence numbers, the time since the previous frame, RSSI, noise floor, channel, and the frame's mean amplitude (the value each frame is divided by when normalized).
- **Table**: one row per subcarrier with Q and I from `csi_data`, amplitude √(Q² + I²), and in the Details view also the normalized amplitude and the phase of I + jQ in radians. Grey rows are guard and null subcarriers.

The page downloads this data the first time you open either view: about 1 MB per minute of recording.

### Reading the numbers

- Power is in dB of power density, using amplitude divided by each frame's mean, so the values have no physical unit and are only useful relative to each other. The noise floor stays at the same level when you change the window length.
- The timestamp of a spectrum is the center of its window, so a short event appears centered on when it happened, smeared over one window length.
- CSI frames up to 50 ms apart are joined by straight-line interpolation. Across a longer gap, nothing is invented: those samples are marked missing. A window with more than 10% missing samples is skipped and shown grey. A window with less counts its missing samples as zero after the mean is removed, and its power is corrected for the lost samples.

### Changing the bands

The bands are saved under `player_settings.frequency.bands` in `session.json` the first time the player saves settings. Edit them there, using up to 8 bands, then reload the page:

```json
"bands": [
  { "name": "breathing", "low_hz": 0.1, "high_hz": 0.5 },
  { "name": "movement", "low_hz": 0.5, "high_hz": 10 }
]
```

A band includes its upper edge but not its lower edge, so a bin on a shared edge is counted once.

## Sync test

1. Record 30 s. Stand so the camera sees you and the board.
2. Wait about 5 s, then wave a hand quickly close to the board. Do this 3 times, about 5 s apart, and hold still in between.
3. Open the session in the player. Step to the start of each wave and compare it with the motion spikes.
4. If the spikes are consistently early or late, move the sync offset slider until they line up. A positive offset moves CSI later. Camera delay usually means a positive value.
5. For a suggested value, run the command below. Trust it only if it says the result is confident, and always confirm by eye.

```powershell
python player.py sessions\<folder> --estimate-sync
```

## Session files

| File | Contents |
| --- | --- |
| `video.mp4` | H.264 video with real, variable frame times |
| `frames.csv` | `frame_index`, `pc_t_ns`, `perf_t_ns`, `pts_us` |
| `csi.npz` | `pc_receive_t_ns`, corrected `csi_t_ns`, `device_ticks_us`, sequence fields, `rssi_dbm`, `csi_data` (int8 pairs, Q then I), and `amplitude` |
| `csi_meta.json` | Subcarrier count, record version, and `/device`, `/capabilities`, `/sensing`, `/wifi` read before recording |
| `diagnostics.csv` | `/diagnostics` once per second. A field the firmware does not report stays empty |
| `session.json` | Times, counts, rates, camera settings, clock fit, `sync_offset_ms`, and `player_settings` (the player's view, CSI details checkbox, and frequency settings) |
| `frequency_cache\` | Results saved by the player's frequency mode. Safe to delete |
| `presence.csv` | Written by `presence.py`: one row per window with state, score and features |

## Project files

- `record.py` runs the camera, encoder, CSI, and diagnostics threads and shows the live window. It writes crash-safe files during recording and converts them to their final form at the end. CSI capture is `DirectRawCSIReceiver` from the ESPectre clone.
- `player.py` computes the CSI signals once at startup and serves them with the video through a small FastAPI app. It also saves the sync offset and contains the automatic offset estimate.
- `frequency.py` holds the frequency-mode processing and its disk cache, using only numpy. The motion signal and per-frame normalization live here too, shared with `player.py`.
- `presence.py` holds the presence vs empty room detector (features, calibration, hysteresis) and its command line. It reuses the frequency-mode processing.
- `timesync.py` holds the device-to-PC clock fit, the frame-to-CSI lookup, and the offset search. It has no hardware or file access, so it is tested with synthetic data.
- `espectre_path.py` finds the ESPectre clone and adds it to `sys.path`. No ESPectre code is copied here.
- `static/` is the web page. `app.js` draws the waterfall and current-frame plots on canvas and uses a local copy of uPlot for the motion and RSSI charts. `frequency.js` draws the frequency-mode panels the same way, and `details.js` fills the CSI details tables.
- `tests/` holds the unit tests and an end-to-end recording test using a fake board and synthetic camera. `make_demo_session.py` builds a synthetic session for trying the player without hardware.

## Tests and demo

```powershell
python -m pytest tests -q
python -m pytest tests\test_frequency.py -q   # frequency mode only
python tests\make_demo_session.py sessions\demo --seconds 60 --offset-ms 80
python player.py sessions\demo
```

## How to read the results

- Timing: a camera frame is stamped when it reaches the PC, after the scene happened. That delay is the main reason for a sync offset.
- Raw amplitude: automatic gain control rescales each packet, so raw amplitude can show vertical stripes that are not movement. Normalized amplitude removes that, and the motion signal always uses it.
- The clock fit cannot remove the smallest network delay, which is likely a few milliseconds.
- Blank columns in the waterfall are time with no CSI frames.
