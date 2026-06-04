# mmRL

**Deep reinforcement learning for limit-order-book market making** on MOEX Si USD/RUB futures.

The agent uses an attention-based LOB encoder ([Guo et al., 2023](https://ieeexplore.ieee.org/document/10191513)) with **PPO** and a Beta policy over continuous spread / pricing-bias actions. Training runs in a latency-aware simulator with rolling microstructure features and inventory-aware rewards. Rule-based baselines (Simple Fixed, Stoikov, Avellaneda–Stoikov) and a **React live dashboard** support comparison and debugging.

Full methodology, hypotheses (H1–H3), and empirical results: [`report.tex`](report.tex).

---

## Stack

| Component | Role |
|-----------|------|
| `src/model/attn_lob.py` | Multi-level LOB → spread & bias |
| `src/agent/ppo.py` | Policy optimization |
| `src/env/mm_env.py` | Execution simulator & reward |
| `src/run_baselines.py` | Baseline sweeps & plots |
| `dashboard-ui/` | Realtime training / market UI |

Configs live under `config/` (Hydra).

---

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd dashboard-ui && npm install && cd ..
```

---

## Run

**Train**

```bash
python3 src/train.py
```

**Evaluate** a checkpoint

```bash
python3 src/eval.py train.checkpoint_path=checkpoints/checkpoint_best.pth
```

**Baselines**

```bash
python3 src/run_baselines.py
```

**Hypothesis tests** (H1–H3 from the report)

```bash
python3 src/test_hypotheses.py
```

Hydra overrides, e.g.:

```bash
python3 src/train.py train.device=cpu train.max_updates=100
python3 src/run_baselines.py train.baseline_mode=random train.baseline_runs=200
```

---

## Dashboard

Enable event streaming during train / eval / baselines:

```bash
python3 src/train.py env.dashboard_enabled=true
```

In two terminals:

```bash
python3 src/dashboard_server.py --events-path .dashboard/events.jsonl --port 8765
cd dashboard-ui && npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). Charts update in near real time; the server also exposes baseline backtest APIs (`/api/backtest/*`).

---

## Outputs

| Path | Contents |
|------|----------|
| `checkpoints/` | Model weights |
| `training_results/` | Training trade logs |
| `baseline_results/` | Baseline plots & stats |
| `test_results/` | Eval plots & stats |
| `.dashboard/events.jsonl` | Live stream (when enabled) |
