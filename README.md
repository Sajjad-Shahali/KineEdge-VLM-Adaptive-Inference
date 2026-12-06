<div align="center">

# KineEdge: VLM Adaptive Inference

**A full-body pose coach that watches you, and speaks. Running locally.**

### ▶ [Open the live presentation](https://sajjad-shahali.github.io/KineEdge-VLM-Adaptive-Inference/)

[![KineEdge presentation](media/kineedge-presentation.gif)](https://sajjad-shahali.github.io/KineEdge-VLM-Adaptive-Inference/)

[Watch the video (MP4, 55 s)](media/kineedge-presentation.mp4) · [Deck source](presentation/KineEdge_Presentation.html)

[![Live demo](https://img.shields.io/badge/Live%20demo-GitHub%20Pages-2ea44f?logo=github&logoColor=white)](https://sajjad-shahali.github.io/KineEdge-VLM-Adaptive-Inference/)
[![Repo](https://img.shields.io/badge/GitHub-KineEdge--VLM--Adaptive--Inference-181717?logo=github)](https://github.com/Sajjad-Shahali/KineEdge-VLM-Adaptive-Inference)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-0097A7?logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?logo=numpy&logoColor=white)
![Qwen](https://img.shields.io/badge/VLM-Qwen3.5--4B-6F42C1)
![LM Studio](https://img.shields.io/badge/Runtime-LM%20Studio-4B32C3)
![JavaScript](https://img.shields.io/badge/Frontend-vanilla%20JS-F7DF1E?logo=javascript&logoColor=black)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?logo=windows&logoColor=white)
![Inference](https://img.shields.io/badge/Inference-100%25%20local-2ea44f)
![Tests](https://img.shields.io/badge/tests-38%20passing-2ea44f?logo=pytest&logoColor=white)
[![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-blue)](LICENSE)
![Status](https://img.shields.io/badge/Status-hackathon%20prototype-orange)
![Medical](https://img.shields.io/badge/Not%20a-medical%20device-red)

caLLMe Champ 2026 · Politecnico di Torino · Health & Accessibility track

> **Origin.** This project was originally built by **[Kiana](https://github.com/kiianasalimi)** ([original repository](https://github.com/kiianasalimi/KineEdge-Adaptive-Multimodal-VLM)) for the hackathon submission. This repository is the continued development line; all new work lands here.

</div>

---

## Contents

- [The problem](#the-problem)
- [What KineEdge does](#what-kineedge-does)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [Configuration](#configuration)
- [HTTP API](#http-api)
- [Measured evidence](#measured-evidence)
- [Privacy](#privacy)
- [Limitations](#limitations)
- [Implemented and planned](#implemented-and-planned)
- [Project structure](#project-structure)
- [Credits and license](#credits-and-license)

## The problem

A trainer video can show you a stretch or an exercise. It cannot see whether you are doing it. KineEdge takes a target pose, watches you copy it through an ordinary camera and tells you what to change, without sending video to a cloud service.

## What KineEdge does

### Full-body coach (`/`)

- Choose a trainer video and the poses that are held still are extracted automatically (up to six), or capture your own pose with a timer.
- Arms, elbows, hips, knees and side lean are compared with the target.
- Skeleton overlay, closeness percentage and the target picture mirrored in the corner.
- One pose becomes a stretch with a hold timer; several poses become a routine with repetitions.
- A local vision-language model words one short correction, and the browser's local voice reads it aloud.

### Whole rep (`/rep`)

For movements where the whole path matters, such as a press, a squat or a row, not just the start and end positions.

1. Load a reference video of the movement done well, a few repetitions, filmed from the side you will use. KineEdge cuts it into repetitions and builds a template of how every joint moves during one repetition.
2. Do the movement live, or load a video of yourself. Each repetition is aligned to the template and scored on the whole path of your joints.
3. For each repetition you get a closeness score, the joints that differed and in which half of the movement, and the tempo against the reference. The local model words one spoken correction from those measurements; its sentence is dropped if it talks about something else.

The score is `100 * exp(-mean deviation / 1.2)`, where the deviation is measured in joint tolerances. It is an engineering mapping, not calibrated against coaches. A good repetition on a different day can score lower if the camera moved.

### Adaptive engine

- A cheap motion check decides when the pose model runs: full rate while you move (up to 15 Hz), about 4 Hz while you are still. A selector on the page switches to fixed rate, and the page shows on how many frames the pose model ran.
- When too few joints are visible the coach gives no score and asks you to step back.
- After 2 s of that, one picture goes to the local vision-language model, which says why it cannot see you (outside the frame, cut off, blocked, too dark). Simple rules answer if the model is unavailable.

These ideas were first built and benchmarked in a single-arm prototype (see [Measured evidence](#measured-evidence)). The full-body coach itself has no accuracy or savings benchmark yet.

## How it works

```mermaid
flowchart LR
    C[Camera or video] --> M[Motion check]
    M --> S[Scheduler]
    S --> P[MediaPipe Pose Lite<br/>CPU]
    P --> F[Joint angles]
    F --> K[Compare with target]
    K --> Q[Qwen3.5-4B<br/>local VLM]
    Q --> V[Local text-to-speech]
    K --> U[On-screen feedback]
    P -- joints unreliable --> A[Step back]
    A -- after 2 s --> Q
```

| Component | Role |
|---|---|
| MediaPipe Pose Landmarker Lite (float16) | Body landmarks, on the CPU |
| KineEdge geometry | 2D joint angles, matching, holds and repetitions, motion-based pose scheduling |
| Qwen3.5-4B (Q4_K_M GGUF + mmproj) | Words the correction from the target picture, the current picture and the measured differences; explains why the body cannot be seen |
| Browser speech synthesis | Reads the sentence with a local Windows voice |
| FastAPI + vanilla HTML/CSS/JS | Loopback-only server and interface |

The vision-language model never changes a measurement, counts a repetition or judges safety. If it praises while a joint is still off, or is unavailable, a rule-based sentence is used instead.

## Quick start

**Requirements:** Windows, Python 3.12, [uv](https://docs.astral.sh/uv/), [LM Studio](https://lmstudio.ai) with `qwen/qwen3.5-4b` downloaded, Edge or Chrome, a webcam.

**1. Install**

```powershell
git clone https://github.com/Sajjad-Shahali/KineEdge-VLM-Adaptive-Inference.git
cd KineEdge-VLM-Adaptive-Inference
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

**2. Download the pose model** into `local_data\models\`

```powershell
New-Item -ItemType Directory -Force local_data\models | Out-Null
Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task -OutFile local_data\models\pose_landmarker_lite.task
```

**3. Start the vision-language model**

```powershell
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" load qwen/qwen3.5-4b --gpu max -c 4096 --identifier qwen3.5-4b -y
& "$env:USERPROFILE\.lmstudio\bin\lms.exe" server start
```

**4. Run KineEdge**

```powershell
.venv\Scripts\python.exe -m uvicorn kineedge.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ and allow the camera.

## Using the app

| Page | Address |
|---|---|
| Full-body coach | http://127.0.0.1:8000/ |
| Whole rep | http://127.0.0.1:8000/rep |
| In-app story | http://127.0.0.1:8000/story |

1. Load a trainer video, or turn on the camera and capture a pose.
2. Remove any pose you do not want.
3. Press **Start coaching**, step back until your whole body is visible, and copy the target.
4. Listen for the spoken correction.

**Presentation deck:** open `presentation/KineEdge_Presentation.html` in a browser. `→` next, `←` back, `N` presenter notes, `M` technical mode, `F` fullscreen.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `KINEEDGE_VLM_URL` | `http://127.0.0.1:1234/v1` | Vision-language server (loopback only) |
| `KINEEDGE_VLM_MODEL` | `qwen3.5-4b` | Model identifier |
| `KINEEDGE_VLM` | `on` | `off` disables the model (degraded fallback) |
| `KINEEDGE_POSE_MODEL` | `local_data/models/pose_landmarker_lite.task` | Pose model file |
| `KINEEDGE_REF_DIR` | `local_data/references` | Saved single-arm prototype references |

## HTTP API

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Pose and model status |
| `POST /api/session` | Start a single-arm prototype session (used by the benchmarks) |
| `POST /api/session/{sid}/frame` | Send one frame |
| `POST /api/session/{sid}/finish`, `/stop` | End a recording or session |
| `GET`, `POST /api/session/{sid}/context` | Framing check |
| `GET`, `DELETE /api/vlm/history` | Recent model requests |
| `GET /api/references`, `DELETE /api/references/{id}` | Saved references |
| `GET /api/results` | Benchmark results |
| `POST /api/coach/frame` | Compare one frame with the target |
| `POST /api/coach/scan`, `/scan/finish` | Extract poses from a video |
| `GET`, `DELETE /api/coach/poses`, `DELETE /api/coach/poses/{index}` | Manage target poses |
| `POST /api/coach/capture`, `/restart` | Capture a pose, restart a routine |
| `POST /api/coach/advice` | One coaching sentence |
| `GET`, `DELETE /api/rep/reference` | The reference movement |
| `POST /api/rep/scan?kind=reference\|attempt&t=`, `/api/rep/scan/finish?kind=` | Read a video frame by frame, then build the reference or score every repetition |
| `POST /api/rep/start`, `/api/rep/frame`, `/api/rep/advice` | Live repetitions and one spoken correction |
| `POST /api/coach/scheduler?mode=adaptive\|fixed` | Choose when the pose model runs |

## Measured evidence

Single-arm prototype only, not the full-body coach. Fixed-rate against adaptive pose scheduling on identical frames, median of 3 runs.

| Input | Mode | Pose calls | Reps | Pipeline s | CPU s | Pose p95 ms |
|---|---|---:|---:|---:|---:|---:|
| Long clip (39 reps) | fixed | 546 | 39 | 6.97 | 20.17 | 12.7 |
| Long clip (39 reps) | adaptive | 546 | 39 | 7.03 | 19.72 | 12.8 |
| Second person (8 reps) | fixed | 90 | 8 | 1.16 | 2.77 | 12.5 |
| Second person (8 reps) | adaptive | 90 | 8 | 1.13 | 2.83 | 12.4 |
| No person in view | fixed | 174 | 0 | 2.74 | 4.73 | 16.0 |
| No person in view | adaptive | 66 | 0 | 1.09 | 3.14 | 15.5 |

- **62.1 % fewer pose calls when nobody is in view; no saving on continuous repetitions**, where there is no rest to skip.
- Framing check on 8 images: simple rules 7/8, Qwen 6/8 (5/8 in an earlier run). Median reply 383 ms.
- With back-to-back model requests, pose p95 rose from 12.7 to 14.2 ms and repetitions stayed 39/39. Peak GPU memory 8008 MiB (whole GPU).
- Machine: Intel Core Ultra 9 275HX with an RTX 5070 Ti Laptop GPU.

Full data: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) and [`benchmarks/results.json`](benchmarks/results.json).

**Reproduce:** place the clips listed in [`benchmarks/manifest.json`](benchmarks/manifest.json) in `local_data/clips/`, then:

```powershell
.venv\Scripts\python.exe benchmarks\run.py
.venv\Scripts\python.exe benchmarks\vlm_eval.py
```

**Tests:**

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Literature behind the design

| Part | Idea used | Source |
|---|---|---|
| Whole-repetition comparison | Joint-angle trajectories aligned with dynamic time warping against a reference | [Ullah et al. 2025](https://consensus.app/papers/details/w:66fd217c-563f-44b1-92ab-c1393a8c4faa/?utm_source=claude_code), [Smakova et al. 2026](https://consensus.app/papers/details/w:2cfa14bd-aba0-42d6-9d0e-6ef2bd45e2d5/?utm_source=claude_code) |
| Score without training data | Convert the warping distance into a 0-100 score; compared with expert ratings (r = 0.86, 21 subjects) | [Yu et al. 2019](https://consensus.app/papers/details/w:8ab0dcff-0dd5-4335-b1de-735c520c5607/?utm_source=claude_code) |
| Lifting from ordinary video | Pose landmarks to joint-angle trajectories compared with a reference repetition; camera side matters | [Turner et al. 2026](https://consensus.app/papers/details/w:4629af08-a519-4e0d-8d17-d81c57023394/?utm_source=claude_code) |
| Smoothing | Low-pass filter whose cut-off rises with speed, so jitter goes without lagging fast movement | [Casiez et al. 2012, 1 euro filter](https://cristal.univ-lille.fr/~casiez/1euro) |
| Repetition counting | Learned counters exist ([RepNet](https://consensus.app/papers/details/w:e4546ed8-da48-4352-84ec-aea70a27d6a1/?utm_source=claude_code)); a threshold state machine on the main joint is used here because it is light and explainable | Ullah et al. 2025 compare an angle-based counter with RepNet |
| Language feedback | Vision-language coaching benchmarks and form feedback from reference pairs | [FormCoach](https://arxiv.org/html/2508.07501v1), [QEVD](https://arxiv.org/abs/2407.08101), [BioCoach](https://arxiv.org/abs/2603.26938), [AIFit](https://openaccess.thecvf.com/content/CVPR2021/papers/Fieraru_AIFit_Automatic_3D_Human-Interpretable_Feedback_Models_for_Fitness_Training_CVPR_2021_paper.pdf) |

Only abstracts and search snippets of these papers were read. They motivate the design; nothing here reproduces their results.

## Privacy

- Frames go only to the loopback server and the loopback model. KineEdge does not record video.
- Target poses of the full-body coach, including their pictures, are saved in `local_data/coach_poses.json`. A whole-rep reference (joint-angle template and one picture) is saved in `local_data/rep_reference.json`. Single-arm prototype references (angle trajectories) are saved in `local_data/references/`. Both can be deleted in the interface.
- LM Studio keeps its own request log under `.lmstudio/server-logs`. In the log checked during development, image data was truncated to a few characters, while prompts and replies were recorded.
- MediaPipe is pinned to 0.10.21 because 1.3.0 was observed contacting a Google logging endpoint.

## Limitations

- Not a medical device. No clinical validation, diagnosis, prescription or safety guarantee.
- One person. Comparison is 2D, so match the camera angle of the target.
- Whole rep mode is checked on synthetic movements and one public jumping-jack clip, not on barbell lifts or against coach ratings. It needs a side view: Turner et al. report that non-side views distort 2D joint angles.
- The full-body coach has no accuracy benchmark, no measured savings from its scheduler, and the quality of its sentences has not been scored.
- Benchmarks use public jumping-jack and ant videos, not rehabilitation footage. Repetition counts were produced in a single machine-assisted pass and not independently verified.
- Call and CPU-time reductions are not energy measurements.
- Results come from a high-end laptop and say nothing about affordable hardware or phones.
- Running with the external network disabled has not been verified.

## Implemented and planned

| Area | Status |
|---|---|
| Full-body pose coach, teach-and-repeat: poses from a trainer video or captured by you, compared joint by joint | Implemented |
| Local Qwen3.5-4B wording of corrections, spoken by browser text-to-speech | Implemented |
| Adaptive pose scheduling (motion gate, rest and active rates) and framing check | Implemented, rate saving not yet measured on camera |
| Whole-repetition scoring against a reference movement (time-warped, per-joint and per-phase cues, tempo) | Implemented, tested on synthetic data and one public clip; not yet validated on barbell lifts |
| Offline benchmarks of pose and model latency | Implemented, see [benchmarks/RESULTS.md](benchmarks/RESULTS.md) |
| Calibrating the whole-rep score against coach ratings | Planned |
| 3D pose, automatic exercise recognition, bar-path view | Planned |
| Heavier pose model when the user is still | Planned |
| Linux and macOS support | Planned |

## Project structure

```text
kineedge/       server, pose, geometry, scheduler, coach, whole-rep analysis, vision-language worker
web/            full-body coach, whole-rep page and story pages
benchmarks/     offline runner, model evaluation, results
tests/          unit and API tests
presentation/   interactive presentation deck
media/          presentation video and preview
```

## Credits and license

Test clips from Wikimedia Commons (not included in this repository): "Jumping Jacks-GcfADxQr0kI.webm" (CC BY 3.0), "The 6-Minute Sweat Workout. Jumping Jacks-NeN8c-94EOo.webm" (CC BY 3.0), "Jumping jack slow motion.webm" (CC0, footage of ants).

Built with [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker), [Qwen](https://github.com/QwenLM), [LM Studio](https://lmstudio.ai) and [FastAPI](https://fastapi.tiangolo.com).

Original project by [Kiana](https://github.com/kiianasalimi). Released under the [PolyForm Noncommercial License 1.0.0](LICENSE). Kiana's original MIT notice is kept in [NOTICE](NOTICE).
