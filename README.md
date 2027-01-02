# ATCC – CCTV Vehicle Counting and Classification

Upload a recorded CCTV video. The app finds every vehicle, counts it once, sorts it into the 21 survey types, checks axles, and produces the Excel traffic survey sheet. It works on **recorded files** (`.dav`, `.mp4`, `.avi`, `.mkv`, `.mov`), not live camera streams. Videos and results stay on this computer.

## How to run

1. Double-click `run_app.bat`, or in PowerShell, from this folder:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\run_app.ps1
   ```
2. Open **http://127.0.0.1:8000**
3. On **Survey days**, type a name for the survey. After it is created, give the origin and destination, or skip this to read them from the video.
4. Choose the **Day 1 folder** and press start. The app shows the road and the counting lines once a day, for the first video. Approve them, or drag or draw them yourself. If you change nothing, it starts by itself after 1 minute.
5. The videos of the day are counted one by one, in hour order. You can pause and go on later, also after the app was closed.
6. When the whole day is counted, check the pictures the app was least sure about (at most 40 a day).
7. Download the two Excel files, then do the same for Day 2 to Day 7.

To count one single video, use **Other tools > Single video**.

Press `Ctrl+C` in the PowerShell window to stop.

**First-time setup on a new PC** (Python 3.13, Node 22, NVIDIA graphics card recommended). The trained models come along through [Git LFS](https://git-lfs.com), which Git for Windows already contains; do not use "Download ZIP", it leaves parts out:
```powershell
git lfs install
git clone --recurse-submodules https://github.com/saranasai-21/YOLO.git
cd YOLO
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend; npm ci; npm run build; cd ..
```
For the graphics card, install the CUDA build of PyTorch from pytorch.org.

## How it works

```
Video -> day/night/fog check -> find vehicles -> follow each one -> count at the red line
      -> decide vehicle type -> check axles -> your review -> Excel
```

- **Count once:** each vehicle is followed by its movement and counted when it passes the red (middle) line. The yellow lines help to check U-turns.
- **People on foot:** a "two-wheeler" that moves at walking pace is a person and is not counted.
- **U-turn:** counted only when the whole turn is visible. Leaving and coming back later is not a U-turn.
- **Day, night or foggy mode** is chosen from the first picture.

## The seven survey days

| You get | What is in it |
|---|---|
| Hourly Data | one file, one sheet for each hour, forward on top and reverse below |
| Daily Data | one file, sheets "Day 1", "Day 2" and so on |

- Both files are made from `Hourly Data.xlsx` and `Daily Data.xlsx` each time you download, so corrections are always included. The two templates are never changed.
- The videos are read from your folder. They are not copied, changed or deleted.
- The clock in the picture decides to which hour a vehicle belongs. It is read every 15 seconds and compared with the time in the file name. A time you set yourself in the video table is never changed.
- **Power breaks:** short files are added to the hour they belong to, also when one file goes over the full hour or the recorder went on in the same file after the break. The sheet says how many minutes of the hour were recorded. Missing minutes are not guessed.
- Windows does not go to sleep while a day is being counted. Keep the laptop plugged in and the lid open.
- If one video cannot be read, the day goes on with the next one and the table shows which one failed.
- Vehicles that were not fully clear but are over the picture limit stay as the app counted them. The page says how many there are.
- A lorry whose axles could not be seen goes to column 19, Others.
- Settings are under `survey:` in `config.yaml`. `reviews_per_day` is the largest number of pictures a day.

## Machine learning models

| Job | Model | File | Trained by us? |
|---|---|---|---|
| Find vehicles | RT-DETRv2-S (UVH-26, Indian traffic) | `models/uvh26_rtdetrv2/` | No, ready-made |
| Decide vehicle type | ConvNeXt-Tiny | `models/vehicle_type_classifier_v2.pt` | Yes |
| Decide vehicle type, night videos | ConvNeXt-Tiny | `models/vehicle_type_classifier_night.pt` | Yes |
| Check axles | RF-DETR | `models/rfdetr_axle_best.pth` | Yes |
| Follow vehicles | Movement matching (a method, not a trained model) | `backend/motion_tracker.py` | – |
| Read the date and time on the video | EasyOCR | `backend/ocr_timestamp.py` | No, ready-made |

### Measured results

| Part | Result | Tested on |
|---|---|---|
| Vehicle finder | found 96.1% of vehicles | 1,000 test images |
| Vehicle type | 98.4% correct | held-back part of our own daytime recordings, labelled by eye |
| Axles | 96.7% exact | 92 test images |
| Counting at night | 233 of 250 vehicles found, 10 wrong extra counts | two 5-minute parts of one night video, counted by eye; the counter was tuned on these parts |
| Counting at night, new part | 115 of 120 vehicles found, 2 wrong extra counts | minutes 20-25 of the same night video, counted by eye; not used for tuning, except that the last fix for walkers came from it |
| Vehicle type at night | 97.2% right (88.8% before the night model) | 286 pictures from minutes 20-32 of the same night video, types read by eye |

These are separate scores for each part, not one score for the whole app. Night video is less accurate because of headlight glare and blur, so review night results. Fog mode has not been tested on real fog video.

## Tech stack

| Part | Used |
|---|---|
| Machine learning | Python, PyTorch, Torchvision, RF-DETR, Supervision, Trackers |
| Video and images | OpenCV, NumPy, Pillow |
| Server | FastAPI, Uvicorn |
| Database | SQLite, SQLAlchemy, Alembic |
| Website | React 18, TypeScript, Vite, Tailwind CSS, Recharts, TanStack Query |
| Excel | openpyxl, pandas |
| Tests | pytest |

## What each file is for

| File or folder | Use |
|---|---|
| `run_app.bat`, `run_app.ps1` | Start the app |
| `config.yaml` | All settings: thresholds, counting lines, vehicle types |
| `requirements.txt` | Python packages |
| `Hourly Data.xlsx`, `Daily Data.xlsx` | Excel templates |
| **`backend/`** | **The server and video processing** |
| `backend/main.py` | Starts the server |
| `backend/pipeline.py` | Runs a video from start to finish |
| `backend/detector.py` | Finds vehicles |
| `backend/motion_tracker.py` | Follows each vehicle by its movement, also behind headlight glare |
| `backend/counting_tracker.py` | Counts each vehicle once at the red line, leaves out people on foot, checks U-turns |
| `backend/tracker.py` | Simpler tracking, used only while the road is being found |
| `backend/commercial_classifier.py` | Runs the vehicle type model |
| `backend/type_decision.py` | Final vehicle type; removes people on foot |
| `backend/wheel_detector.py` | Checks wheels and axles |
| `backend/video_utils.py` | Reads video; day/night/fog check |
| `backend/ocr_timestamp.py` | Reads date and time from the picture |
| `backend/auto_setup.py` | Finds the road and places the counting lines |
| `backend/survey_days.py` | Runs a day folder video by video; picks the pictures to check |
| `backend/survey_workbooks.py` | Makes the hourly and daily Excel files of a survey |
| `backend/line_approval.py` | Shows the counting lines and waits for your approval |
| `backend/exporter.py` | Writes the Excel sheet of a single video |
| `backend/preflight.py` | Checks before a run starts |
| `backend/app/api/v1.py` | Links the website to the server |
| `backend/app/api/surveys.py` | Links the survey pages to the server |
| `backend/app/database/` | Database tables |
| **`frontend/`** | **The website** (`src/` is code, `dist/` is the built version) |
| `models/` | Trained model files (about 640 MB, stored with Git LFS); sources and licences in `models/README.md` |
| `ml/` | Training, data preparation and accuracy checks; some parts are also used by the app |
| `scripts/` | Helper tools |
| `tests/` | Automatic tests |
| `outputs/` | Results and vehicle pictures |
| `artifacts/db/` | The saved database |

Run the tests with `.\.venv\Scripts\python.exe -m pytest tests -q`.
