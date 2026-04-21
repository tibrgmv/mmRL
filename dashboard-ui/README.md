# MMRL Realtime Dashboard

Minimal React UI for live simulation monitoring.

## 1) Enable stream in simulation config

Run train/eval/baselines with:

```bash
python src/train.py env.dashboard_enabled=true
```

Optional overrides:

- `env.dashboard_stream_path=".dashboard/events.jsonl"`
- `env.dashboard_reset_on_start=true`
- `env.dashboard_flush_interval_seconds=0.25`

## 2) Start API server

```bash
python src/dashboard_server.py --events-path ".dashboard/events.jsonl" --port 8765
```

## 3) Start UI

```bash
cd dashboard-ui
npm install
npm run dev
```

Open http://127.0.0.1:5173

The UI updates in near real time, supports drag/resize panels, and has zoom controls (`Brush`) on all charts.
