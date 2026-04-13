# AI-Based Smart Exam Hall Monitoring System

Real-time prototype that uses your local webcam to detect suspicious activities (e.g. cheating, phone use, looking away) and streams processed video + alerts to a supervisor dashboard.

## Architecture

- **Backend**: Python, FastAPI, WebSocket at `/ws/stream`. OpenCV captures webcam; YOLOv8 (nano) detects person + cell phone; MediaPipe Face Mesh gives head pose (Straight / Left / Right / Down). Ensemble rules trigger Yellow/Red alerts.
- **Frontend**: React (TypeScript), Tailwind CSS. Dark-themed dashboard with live video, status panel, alerts sidebar, and Pause Monitoring toggle.

## Quick Start

### 1. Backend (Python)

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
python main.py
```

Server runs at **http://localhost:8000**. First run will download the YOLOv8 nano weights.

### 2. Frontend (React)

```bash
cd frontend
npm install
npm run dev
```

Dashboard runs at **http://localhost:3000**. It proxies `/ws/stream` and `/api` to the backend.

### 3. Use

- Allow browser camera if prompted (the backend uses `cv2.VideoCapture(0)` on the server machine, not the browser).
- Ensure your webcam is free for the backend (no other app using it).
- Use **Pause Monitoring** to temporarily ignore alerts (e.g. washroom break).

## API

| Endpoint | Description |
|----------|-------------|
| `GET /` | Service info |
| `GET /api/pause` | Get pause state |
| `POST /api/pause` | Set pause `{ "paused": true \| false }` |
| `WS /ws/stream` | Live stream: `{ frame, status, alerts, paused }` |

## Alert Rules

- **Yellow – Out of Frame / Missing**: Person detected but face not detected for > 3 seconds.
- **Red – Potential Cheating**: Cell phone detected and head pose “Down”.
- **Yellow**: Cell phone detected with head “Straight” or other.

## Project Layout

```
prototype/
├── backend/
│   ├── main.py           # FastAPI, WebSocket, OpenCV, YOLO, MediaPipe, rules
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/   # VideoStream, StatusPanel, AlertsSidebar, PauseToggle
│   │   ├── hooks/        # useStream, usePause
│   │   ├── types.ts
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   ├── vite.config.ts
│   └── tailwind.config.js
└── README.md
```

## Notes

- **Webcam**: Backend uses the default camera (`0`). Change in `main.py` if needed.
- **Performance**: YOLOv8n and single-face MediaPipe keep CPU/GPU load moderate; adjust frame skip or resolution in `main.py` if required.
