import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { WidthProvider, Responsive } from "react-grid-layout";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { createChart } from "lightweight-charts";
import "react-grid-layout/css/styles.css";
import "react-resizable/css/styles.css";

const ResponsiveGridLayout = WidthProvider(Responsive);
const LAYOUT_STORAGE_KEY = "mmrl-dashboard-layouts-v2";

const DEFAULT_LAYOUTS = {
  lg: [
    { i: "stats", x: 0, y: 0, w: 12, h: 2, minH: 2 },
    { i: "candles", x: 0, y: 2, w: 12, h: 8, minH: 6 },
    { i: "price", x: 0, y: 10, w: 8, h: 7, minH: 5 },
    { i: "pnl", x: 8, y: 10, w: 4, h: 7, minH: 5 },
    { i: "fills", x: 0, y: 17, w: 3, h: 5, minH: 4 },
    { i: "exec", x: 3, y: 17, w: 9, h: 5, minH: 4 },
  ],
};

const CANDLE_INTERVALS = [
  { id: 1, label: "1s" },
  { id: 5, label: "5s" },
  { id: 15, label: "15s" },
  { id: 60, label: "1m" },
  { id: 300, label: "5m" },
];
const MIN_ZOOM_SPAN_SEC = 8;
const ZOOM_STEP = 0.16;
const CHART_GRID_COLOR = "rgba(120, 140, 170, 0.16)";
const CHART_AXIS_COLOR = "rgba(120, 140, 170, 0.35)";
const AXIS_TICK_STYLE = { fill: "#9aa4b2", fontSize: 11 };
const LEGEND_STYLE = { color: "#9aa4b2", fontSize: 11 };

function loadSavedLayouts() {
  if (typeof window === "undefined") {
    return DEFAULT_LAYOUTS;
  }
  try {
    const raw = window.localStorage.getItem(LAYOUT_STORAGE_KEY);
    if (!raw) {
      return DEFAULT_LAYOUTS;
    }
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") {
      return DEFAULT_LAYOUTS;
    }
    return parsed;
  } catch {
    return DEFAULT_LAYOUTS;
  }
}

function formatNumber(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "n/a";
  }
  return Number(value).toFixed(digits);
}

function formatTimeTick(unixSeconds) {
  const sec = Number(unixSeconds);
  if (!Number.isFinite(sec)) {
    return "";
  }
  return new Date(sec * 1000).toLocaleTimeString([], {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function getTimeBounds(series) {
  if (!Array.isArray(series) || series.length === 0) {
    return null;
  }
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const row of series) {
    const t = Number(row.timeSec);
    if (!Number.isFinite(t)) {
      continue;
    }
    min = Math.min(min, t);
    max = Math.max(max, t);
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return null;
  }
  if (min === max) {
    return { min: min - 1, max: max + 1 };
  }
  return { min, max };
}

function clampDomain(domain, bounds) {
  if (!bounds || !Array.isArray(domain) || domain.length !== 2) {
    return null;
  }
  let [start, end] = domain.map((value) => Number(value));
  if (!Number.isFinite(start) || !Number.isFinite(end)) {
    return [bounds.min, bounds.max];
  }
  if (start > end) {
    [start, end] = [end, start];
  }

  const fullSpan = Math.max(bounds.max - bounds.min, MIN_ZOOM_SPAN_SEC);
  const minSpan = Math.min(MIN_ZOOM_SPAN_SEC, fullSpan);
  let span = Math.max(end - start, minSpan);
  span = Math.min(span, fullSpan);

  const center = (start + end) / 2;
  let nextStart = center - span / 2;
  let nextEnd = center + span / 2;

  if (nextStart < bounds.min) {
    const shift = bounds.min - nextStart;
    nextStart += shift;
    nextEnd += shift;
  }
  if (nextEnd > bounds.max) {
    const shift = nextEnd - bounds.max;
    nextStart -= shift;
    nextEnd -= shift;
  }

  nextStart = Math.max(bounds.min, nextStart);
  nextEnd = Math.min(bounds.max, nextEnd);

  return [nextStart, nextEnd];
}

function useIndependentTimeZoom(series) {
  const bounds = useMemo(() => getTimeBounds(series), [series]);
  const [domain, setDomain] = useState(null);
  const dragRef = useRef(null);
  const domainRef = useRef(null);
  const pendingDomainRef = useRef(null);
  const rafRef = useRef(null);

  const applyDomainDeferred = useCallback((nextDomain) => {
    pendingDomainRef.current = nextDomain;
    if (rafRef.current !== null) {
      return;
    }
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null;
      const next = pendingDomainRef.current;
      pendingDomainRef.current = null;
      if (!next) {
        return;
      }
      const prev = domainRef.current;
      if (
        prev &&
        Math.abs(prev[0] - next[0]) < 1e-6 &&
        Math.abs(prev[1] - next[1]) < 1e-6
      ) {
        return;
      }
      domainRef.current = next;
      setDomain(next);
    });
  }, []);

  useEffect(() => {
    if (!bounds) {
      setDomain(null);
      domainRef.current = null;
      dragRef.current = null;
      return;
    }
    const clamped = domainRef.current ? clampDomain(domainRef.current, bounds) : null;
    domainRef.current = clamped;
    setDomain(clamped);
  }, [bounds]);

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
      }
    };
  }, []);

  const onWheel = useCallback(
    (event) => {
      if (!bounds) {
        return;
      }
      event.preventDefault();
      const container = event.currentTarget;
      const rect = container.getBoundingClientRect();
      const width = Math.max(rect.width, 1);
      const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / width));

      const base = domainRef.current ?? [bounds.min, bounds.max];
      const span = Math.max(base[1] - base[0], MIN_ZOOM_SPAN_SEC);
      // Match candles behavior: wheel down zooms in, wheel up zooms out.
      const zoomFactor = event.deltaY > 0 ? 1 - ZOOM_STEP : 1 + ZOOM_STEP;
      const nextSpan = Math.max(MIN_ZOOM_SPAN_SEC, Math.min(bounds.max - bounds.min, span * zoomFactor));
      const anchor = base[0] + span * ratio;
      const nextStart = anchor - nextSpan * ratio;
      const nextEnd = nextStart + nextSpan;
      const next = clampDomain([nextStart, nextEnd], bounds);
      if (next) {
        applyDomainDeferred(next);
      }
    },
    [applyDomainDeferred, bounds]
  );

  const onMouseDown = useCallback(
    (chartState) => {
      if (!bounds) {
        return;
      }
      const activeLabel = Number(chartState?.activeLabel);
      if (!Number.isFinite(activeLabel)) {
        return;
      }
      dragRef.current = {
        anchorLabel: activeLabel,
        domainAtStart: domainRef.current ?? [bounds.min, bounds.max],
      };
    },
    [bounds]
  );

  const onMouseMove = useCallback(
    (chartState) => {
      if (!bounds || !dragRef.current) {
        return;
      }
      const activeLabel = Number(chartState?.activeLabel);
      if (!Number.isFinite(activeLabel)) {
        return;
      }
      const delta = activeLabel - dragRef.current.anchorLabel;
      const [start, end] = dragRef.current.domainAtStart;
      const next = clampDomain([start - delta, end - delta], bounds);
      if (next) {
        applyDomainDeferred(next);
      }
    },
    [applyDomainDeferred, bounds]
  );

  const stopPan = useCallback(() => {
    dragRef.current = null;
  }, []);

  const resetZoom = useCallback(() => {
    domainRef.current = null;
    setDomain(null);
  }, []);

  const xDomain = bounds ? domain ?? [bounds.min, bounds.max] : ["dataMin", "dataMax"];

  return { xDomain, onWheel, onMouseDown, onMouseMove, stopPan, resetZoom };
}

function useDashboardData(limit = 3000, pollMs = 700) {
  const [events, setEvents] = useState([]);
  const [summary, setSummary] = useState(null);
  const [isConnected, setIsConnected] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    let isActive = true;
    let timerId = null;

    async function tick() {
      try {
        const response = await fetch(`/api/snapshot?limit=${limit}`);
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        const payload = await response.json();
        if (!isActive) {
          return;
        }
        setEvents(Array.isArray(payload.events) ? payload.events : []);
        setSummary(payload.summary ?? null);
        setIsConnected(true);
        setError(null);
      } catch (fetchError) {
        if (isActive) {
          setIsConnected(false);
          setError(String(fetchError));
        }
      } finally {
        if (isActive) {
          timerId = window.setTimeout(tick, pollMs);
        }
      }
    }

    tick();
    return () => {
      isActive = false;
      if (timerId !== null) {
        window.clearTimeout(timerId);
      }
    };
  }, [limit, pollMs]);

  return { events, summary, isConnected, error };
}

function buildSeries(events) {
  if (!Array.isArray(events) || events.length === 0) {
    return [];
  }

  const sorted = [...events].sort((a, b) => {
    const at = Number(a.ts ?? 0);
    const bt = Number(b.ts ?? 0);
    return at - bt;
  });

  let fallbackSeq = -1;
  let fallbackTime = 0;
  return sorted.map((event) => {
    const streamIdx = Number(event.stream_idx);
    if (Number.isFinite(streamIdx)) {
      fallbackSeq = Math.max(fallbackSeq + 1, streamIdx);
    } else {
      fallbackSeq += 1;
    }
    const tsRaw = Number(event.ts);
    if (Number.isFinite(tsRaw) && tsRaw > 0) {
      fallbackTime = Math.max(fallbackTime + 1, Math.floor(tsRaw));
    } else {
      fallbackTime += 1;
    }

    return {
      ...event,
      seq: fallbackSeq,
      timeSec: fallbackTime,
      buyExecCount: (event.executed_trades || []).filter((trade) => String(trade.side).toLowerCase() === "buy").length,
      sellExecCount: (event.executed_trades || []).filter((trade) => String(trade.side).toLowerCase() === "sell").length,
    };
  });
}

function buildCandles(series, intervalSeconds = 5) {
  if (!Array.isArray(series) || series.length === 0) {
    return { candles: [], markers: [] };
  }
  const candleRows = [];
  const markers = [];
  const markerDrafts = [];
  const candleByTime = new Map();
  const safeInterval = Math.max(1, Number(intervalSeconds) || 1);

  for (const row of series) {
    const mid = Number(row.mid_price);
    const t = Number(row.timeSec);
    if (!Number.isFinite(mid) || !Number.isFinite(t)) {
      continue;
    }
    const bucketTime = Math.floor(t / safeInterval) * safeInterval;
    let candle = candleByTime.get(bucketTime);
    if (!candle) {
      candle = {
        time: bucketTime,
        open: mid,
        high: mid,
        low: mid,
        close: mid,
      };
      candleByTime.set(bucketTime, candle);
    } else {
      candle.high = Math.max(candle.high, mid);
      candle.low = Math.min(candle.low, mid);
      candle.close = mid;
    }
  }

  const orderedTimes = Array.from(candleByTime.keys()).sort((a, b) => a - b);
  for (const bucketTime of orderedTimes) {
    candleRows.push(candleByTime.get(bucketTime));
  }

  for (const row of series) {
    for (const trade of row.executed_trades || []) {
      const price = Number(trade.price);
      if (!Number.isFinite(price)) {
        continue;
      }
      const t = Number(row.timeSec);
      if (!Number.isFinite(t)) {
        continue;
      }
      const bucketTime = Math.floor(t / safeInterval) * safeInterval;
      const candle = candleByTime.get(bucketTime);
      if (!candle) {
        continue;
      }
      const side = String(trade.side || "").toLowerCase();
      if (side !== "buy" && side !== "sell") {
        continue;
      }
      markerDrafts.push({ time: candle.time, side, price });
    }
  }

  // Build slight opacity gradient within clusters on the same candle/side.
  const totalByGroup = new Map();
  for (const draft of markerDrafts) {
    const key = `${draft.time}:${draft.side}`;
    totalByGroup.set(key, (totalByGroup.get(key) || 0) + 1);
  }

  const seenByGroup = new Map();
  for (const draft of markerDrafts) {
    const key = `${draft.time}:${draft.side}`;
    const total = totalByGroup.get(key) || 1;
    const seen = (seenByGroup.get(key) || 0) + 1;
    seenByGroup.set(key, seen);

    const ratio = total <= 1 ? 1 : seen / total;
    const alpha = 0.35 + 0.55 * ratio;
    const isBuy = draft.side === "buy";

    markers.push({
      time: draft.time,
      price: draft.price,
      position: isBuy ? "belowBar" : "aboveBar",
      color: isBuy
        ? `rgba(73, 233, 56, ${alpha.toFixed(3)})`
        : `rgba(239, 68, 68, ${alpha.toFixed(3)})`,
      side: draft.side,
    });
  }

  return { candles: candleRows, markers };
}

export default function App() {
  const [layouts, setLayouts] = useState(() => loadSavedLayouts());
  const [limit, setLimit] = useState(3000);
  const [candleIntervalSec, setCandleIntervalSec] = useState(5);
  const { events, summary, isConnected, error } = useDashboardData(limit, 700);
  const series = useMemo(() => buildSeries(events), [events]);
  const { candles, markers: candleMarkers } = useMemo(
    () => buildCandles(series, candleIntervalSec),
    [series, candleIntervalSec]
  );

  const latest = summary || null;
  const latestSeq = series.length > 0 ? series[series.length - 1].seq : "n/a";
  const latestTime = series.length > 0 ? formatTimeTick(series[series.length - 1].timeSec) : "n/a";
  const pnlZoom = useIndependentTimeZoom(series);
  const fillsZoom = useIndependentTimeZoom(series);
  const execZoom = useIndependentTimeZoom(series);

  useEffect(() => {
    try {
      window.localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(layouts));
    } catch {
      // Ignore storage write errors (private mode/quota).
    }
  }, [layouts]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1>MMRL Dashboard</h1>
        </div>
        <div className="topbar-controls">
          <label htmlFor="point-limit">Window:</label>
          <select id="point-limit" value={limit} onChange={(event) => setLimit(Number(event.target.value))}>
            <option value={1000}>1k points</option>
            <option value={3000}>3k points</option>
            <option value={6000}>6k points</option>
            <option value={12000}>12k points</option>
          </select>
          <label htmlFor="candle-interval">Candles:</label>
          <select
            id="candle-interval"
            value={candleIntervalSec}
            onChange={(event) => setCandleIntervalSec(Number(event.target.value))}
          >
            {CANDLE_INTERVALS.map((item) => (
              <option key={item.id} value={item.id}>
                {item.label}
              </option>
            ))}
          </select>
          <span className={`status-pill ${isConnected ? "ok" : "bad"}`}>
            {isConnected ? "live" : "offline"}
          </span>
        </div>
      </header>

      {!isConnected && (
        <div className="banner warning">
          API недоступен. Запусти `python src/dashboard_server.py` и симуляцию с `env.dashboard_enabled=true`.
          {error ? ` (${error})` : ""}
        </div>
      )}

      <ResponsiveGridLayout
        className="layout"
        layouts={layouts}
        breakpoints={{ lg: 1200, md: 996, sm: 768, xs: 480, xxs: 0 }}
        cols={{ lg: 12, md: 10, sm: 6, xs: 4, xxs: 2 }}
        rowHeight={42}
        margin={[12, 12]}
        onLayoutChange={(currentLayout, allLayouts) => setLayouts(allLayouts)}
        draggableHandle=".panel-title"
      >
        <section key="stats" className="panel stats-panel">
          <div className="panel-title">Overview</div>
          <div className="stats-grid">
            <Metric label="Stream Step" value={latestSeq} />
            {/* <Metric label="Last Time" value={latestTime} /> */}
            <Metric label="Episode" value={latest?.episode_id ?? "n/a"} />
            <Metric label="PnL" value={formatNumber(latest?.pnl)} />
            <Metric label="Inventory" value={formatNumber(latest?.inventory)} />
            <Metric label="Reward" value={formatNumber(latest?.reward)} />
            <Metric label="Fill Ratio" value={formatNumber(latest?.fill_ratio, 3)} />
            <Metric label="Trades Total" value={latest?.total_trades ?? 0} />
            <Metric label="Buy / Sell" value={`${latest?.buy_trades ?? 0} / ${latest?.sell_trades ?? 0}`} />
          </div>
        </section>

        <section key="price" className="panel">
          <div className="panel-title">Mid Price + Executions (Single Stream)</div>
          <ExchangeMidPriceChart series={series} />
        </section>

        <section key="candles" className="panel">
          <div className="panel-title">Candles (Mid Price) + Bot Executions</div>
          <ExchangeCandlesChart candles={candles} markers={candleMarkers} />
        </section>

        <section key="pnl" className="panel">
          <div className="panel-title">PnL</div>
          <ChartWrapper onWheel={pnlZoom.onWheel} onDoubleClick={pnlZoom.resetZoom}>
            <LineChart
              data={series}
              onMouseDown={pnlZoom.onMouseDown}
              onMouseMove={pnlZoom.onMouseMove}
              onMouseUp={pnlZoom.stopPan}
              onMouseLeave={pnlZoom.stopPan}
            >
              <CartesianGrid stroke={CHART_GRID_COLOR} />
              <XAxis
                type="number"
                dataKey="timeSec"
                domain={pnlZoom.xDomain}
                allowDataOverflow
                axisLine={{ stroke: CHART_AXIS_COLOR }}
                tickLine={false}
                tick={AXIS_TICK_STYLE}
                tickFormatter={formatTimeTick}
              />
              <YAxis axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
              <Tooltip labelFormatter={(value) => formatTimeTick(value)} />
              <Legend wrapperStyle={LEGEND_STYLE} />
              <Line type="monotone" dataKey="pnl" name="PnL" stroke="#aeb8c4" dot={false} isAnimationActive={false} />
            </LineChart>
          </ChartWrapper>
        </section>

        <section key="fills" className="panel">
          <div className="panel-title">Fill & Liquidity</div>
          <ChartWrapper onWheel={fillsZoom.onWheel} onDoubleClick={fillsZoom.resetZoom}>
            <AreaChart
              data={series}
              onMouseDown={fillsZoom.onMouseDown}
              onMouseMove={fillsZoom.onMouseMove}
              onMouseUp={fillsZoom.stopPan}
              onMouseLeave={fillsZoom.stopPan}
            >
              <CartesianGrid stroke={CHART_GRID_COLOR} />
              <XAxis
                type="number"
                dataKey="timeSec"
                domain={fillsZoom.xDomain}
                allowDataOverflow
                axisLine={{ stroke: CHART_AXIS_COLOR }}
                tickLine={false}
                tick={AXIS_TICK_STYLE}
                tickFormatter={formatTimeTick}
              />
              <YAxis axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
              <Tooltip labelFormatter={(value) => formatTimeTick(value)} />
              <Legend wrapperStyle={LEGEND_STYLE} />
              <Area type="monotone" dataKey="step_requested_volume" name="Requested Vol" stroke="#9ea8b6" fill="rgba(158, 168, 182, 0.22)" isAnimationActive={false} />
              <Area type="monotone" dataKey="step_executed_volume" name="Executed Vol" stroke="#22c55e" fill="rgba(34, 197, 94, 0.20)" isAnimationActive={false} />
              <Line type="monotone" dataKey="step_fill_ratio" name="Fill Ratio" stroke="#7f8b9d" dot={false} isAnimationActive={false} />
            </AreaChart>
          </ChartWrapper>
        </section>

        <section key="exec" className="panel">
          <div className="panel-title">Execution Intensity</div>
          <ChartWrapper onWheel={execZoom.onWheel} onDoubleClick={execZoom.resetZoom}>
            <LineChart
              data={series}
              onMouseDown={execZoom.onMouseDown}
              onMouseMove={execZoom.onMouseMove}
              onMouseUp={execZoom.stopPan}
              onMouseLeave={execZoom.stopPan}
            >
              <CartesianGrid stroke={CHART_GRID_COLOR} />
              <XAxis
                type="number"
                dataKey="timeSec"
                domain={execZoom.xDomain}
                allowDataOverflow
                axisLine={{ stroke: CHART_AXIS_COLOR }}
                tickLine={false}
                tick={AXIS_TICK_STYLE}
                tickFormatter={formatTimeTick}
              />
              <YAxis axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
              <Tooltip labelFormatter={(value) => formatTimeTick(value)} />
              <Legend wrapperStyle={LEGEND_STYLE} />
              <Line type="monotone" dataKey="n_trades_step" name="Trades/Step" stroke="rgba(148, 163, 184, 0.74)" strokeWidth={1.2} dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="buyExecCount" name="Buy Count" stroke="rgba(34, 197, 94, 0.75)" strokeWidth={1.9} dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="sellExecCount" name="Sell Count" stroke="rgba(239, 68, 68, 0.75)" strokeWidth={1.9} dot={false} isAnimationActive={false} />
            </LineChart>
          </ChartWrapper>
        </section>
      </ResponsiveGridLayout>
    </div>
  );
}

function Metric({ label, value }) {
  return (
    <div className="metric-card">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ExchangeMidPriceChart({ series }) {
  const rootRef = useRef(null);
  const chartRef = useRef(null);
  const lineSeriesRef = useRef(null);
  const markersRef = useRef([]);
  const overlayRafRef = useRef(null);
  const overlayRebuildRef = useRef(() => {});
  const hasFittedContentRef = useRef(false);
  const [overlayTriangles, setOverlayTriangles] = useState([]);

  useEffect(() => {
    if (!rootRef.current) {
      return;
    }

    const chart = createChart(rootRef.current, {
      layout: {
        background: { color: "#070b12" },
        textColor: "#9aa4b2",
      },
      grid: {
        vertLines: { color: "rgba(120, 140, 170, 0.16)" },
        horzLines: { color: "rgba(120, 140, 170, 0.16)" },
      },
      rightPriceScale: {
        borderColor: "rgba(120, 140, 170, 0.35)",
      },
      timeScale: {
        borderColor: "rgba(120, 140, 170, 0.35)",
        rightOffset: 4,
        timeVisible: true,
        secondsVisible: true,
      },
      crosshair: {
        mode: 0,
      },
    });

    const lineSeries = chart.addLineSeries({
      color: "#aeb8c4",
      lineWidth: 2,
      lastValueVisible: true,
      priceLineVisible: false,
      crosshairMarkerVisible: false,
    });

    chartRef.current = chart;
    lineSeriesRef.current = lineSeries;

    const rebuildOverlay = () => {
      if (!chartRef.current || !lineSeriesRef.current || !rootRef.current) {
        return;
      }
      const ts = chartRef.current.timeScale();
      const rightScaleWidth = chartRef.current.priceScale("right").width() || 0;
      const plotWidth = Math.max(0, rootRef.current.clientWidth - rightScaleWidth);
      const next = [];
      for (const marker of markersRef.current) {
        const x = ts.timeToCoordinate(Number(marker.time));
        const y = lineSeriesRef.current.priceToCoordinate(Number(marker.price));
        if (!Number.isFinite(x) || !Number.isFinite(y)) {
          continue;
        }
        if (x < 0 || x > plotWidth) {
          continue;
        }
        next.push({
          x,
          y,
          color: marker.color,
          side: marker.side,
        });
      }
      setOverlayTriangles(next);
    };
    overlayRebuildRef.current = rebuildOverlay;

    chart.timeScale().subscribeVisibleLogicalRangeChange(rebuildOverlay);

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        chart.applyOptions({ width, height });
        if (overlayRafRef.current !== null) {
          cancelAnimationFrame(overlayRafRef.current);
        }
        overlayRafRef.current = requestAnimationFrame(rebuildOverlay);
      }
    });
    resizeObserver.observe(rootRef.current);

    return () => {
      chart.timeScale().unsubscribeVisibleLogicalRangeChange(rebuildOverlay);
      resizeObserver.disconnect();
      if (overlayRafRef.current !== null) {
        cancelAnimationFrame(overlayRafRef.current);
      }
      chart.remove();
      chartRef.current = null;
      lineSeriesRef.current = null;
      hasFittedContentRef.current = false;
      setOverlayTriangles([]);
    };
  }, []);

  useEffect(() => {
    if (!lineSeriesRef.current || !chartRef.current) {
      return;
    }

    const lineData = [];
    const nextMarkers = [];
    for (const row of series) {
      const time = Number(row.timeSec);
      const mid = Number(row.mid_price);
      if (Number.isFinite(time) && Number.isFinite(mid)) {
        lineData.push({ time, value: mid });
      }
      for (const trade of row.executed_trades || []) {
        const price = Number(trade.price);
        if (!Number.isFinite(time) || !Number.isFinite(price)) {
          continue;
        }
        const side = String(trade.side || "").toLowerCase();
        if (side !== "buy" && side !== "sell") {
          continue;
        }
        nextMarkers.push({
          time,
          price,
          side,
          color: side === "buy" ? "rgba(73, 233, 56, 0.95)" : "rgba(239, 68, 68, 0.95)",
        });
      }
    }

    markersRef.current = nextMarkers;
    lineSeriesRef.current.setData(lineData);
    if (!hasFittedContentRef.current && lineData.length > 0) {
      chartRef.current.timeScale().fitContent();
      hasFittedContentRef.current = true;
    }
    if (overlayRafRef.current !== null) {
      cancelAnimationFrame(overlayRafRef.current);
    }
    overlayRafRef.current = requestAnimationFrame(() => {
      overlayRebuildRef.current();
    });
  }, [series]);

  return (
    <div className="tv-like-candles-wrapper dark-candles">
      <div className="tv-like-candles" ref={rootRef} />
      <svg className="tv-like-overlay" preserveAspectRatio="none">
        <defs>
          <filter id="midTriangleGlow">
            <feGaussianBlur stdDeviation="1.1" result="coloredBlur" />
            <feMerge>
              <feMergeNode in="coloredBlur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>
        {overlayTriangles.map((point, idx) => {
          const size = 7;
          const points =
            point.side === "buy"
              ? `${point.x},${point.y} ${point.x - size},${point.y + size * 1.7} ${point.x + size},${point.y + size * 1.7}`
              : `${point.x},${point.y} ${point.x - size},${point.y - size * 1.7} ${point.x + size},${point.y - size * 1.7}`;
          return (
            <polygon
              key={`${idx}-${point.x}-${point.y}`}
              points={points}
              fill={point.color}
              filter="url(#midTriangleGlow)"
            />
          );
        })}
      </svg>
    </div>
  );
}

function ExchangeCandlesChart({ candles, markers }) {
  const rootRef = useRef(null);
  const chartRef = useRef(null);
  const candleSeriesRef = useRef(null);
  const markersRef = useRef([]);
  const overlayRafRef = useRef(null);
  const overlayRebuildRef = useRef(() => {});
  const hasFittedContentRef = useRef(false);
  const [overlayTriangles, setOverlayTriangles] = useState([]);

  useEffect(() => {
    if (!rootRef.current) {
      return;
    }

    const chart = createChart(rootRef.current, {
      layout: {
        background: { color: "#070b12" },
        textColor: "#9aa4b2",
      },
      grid: {
        vertLines: { color: "rgba(120, 140, 170, 0.16)" },
        horzLines: { color: "rgba(120, 140, 170, 0.16)" },
      },
      rightPriceScale: {
        borderColor: "rgba(120, 140, 170, 0.35)",
      },
      timeScale: {
        borderColor: "rgba(120, 140, 170, 0.35)",
        rightOffset: 4,
        timeVisible: true,
        secondsVisible: true,
      },
      crosshair: {
        mode: 0,
      },
    });

    const candleSeries = chart.addCandlestickSeries({
      // Keep one clean hue per side; semi-transparent bodies like exchange UIs.
      upColor: "rgba(34, 197, 94, 0.50)",
      downColor: "rgba(239, 68, 68, 0.50)",
      borderUpColor: "rgba(34, 197, 94, 0.95)",
      borderDownColor: "rgba(239, 68, 68, 0.95)",
      wickUpColor: "rgba(34, 197, 94, 0.95)",
      wickDownColor: "rgba(239, 68, 68, 0.95)",
      borderVisible: true,
      priceLineVisible: false,
    });

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;

    const rebuildOverlay = () => {
      if (!chartRef.current || !candleSeriesRef.current || !rootRef.current) {
        return;
      }
      const ts = chartRef.current.timeScale();
      const rightScaleWidth = chartRef.current.priceScale("right").width() || 0;
      const plotWidth = Math.max(0, rootRef.current.clientWidth - rightScaleWidth);
      const next = [];
      for (const marker of markersRef.current) {
        const x = ts.timeToCoordinate(Number(marker.time));
        const y = candleSeriesRef.current.priceToCoordinate(Number(marker.price));
        if (!Number.isFinite(x) || !Number.isFinite(y)) {
          continue;
        }
        if (x < 0 || x > plotWidth) {
          continue;
        }
        next.push({
          x,
          y,
          color: marker.color,
          side: marker.side,
        });
      }
      setOverlayTriangles(next);
    };
    overlayRebuildRef.current = rebuildOverlay;

    chart.timeScale().subscribeVisibleLogicalRangeChange(rebuildOverlay);

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        chart.applyOptions({ width, height });
        if (overlayRafRef.current !== null) {
          cancelAnimationFrame(overlayRafRef.current);
        }
        overlayRafRef.current = requestAnimationFrame(rebuildOverlay);
      }
    });
    resizeObserver.observe(rootRef.current);

    return () => {
      chart.timeScale().unsubscribeVisibleLogicalRangeChange(rebuildOverlay);
      resizeObserver.disconnect();
      if (overlayRafRef.current !== null) {
        cancelAnimationFrame(overlayRafRef.current);
      }
      chart.remove();
      chartRef.current = null;
      candleSeriesRef.current = null;
      hasFittedContentRef.current = false;
      setOverlayTriangles([]);
    };
  }, []);

  useEffect(() => {
    if (!candleSeriesRef.current || !chartRef.current) {
      return;
    }
    markersRef.current = markers;
    const candleData = candles.map((item) => ({
      time: Number(item.time),
      open: Number(item.open),
      high: Number(item.high),
      low: Number(item.low),
      close: Number(item.close),
    }));
    candleSeriesRef.current.setData(candleData);
    if (!hasFittedContentRef.current && candleData.length > 0) {
      chartRef.current.timeScale().fitContent();
      hasFittedContentRef.current = true;
    }
    if (overlayRafRef.current !== null) {
      cancelAnimationFrame(overlayRafRef.current);
    }
    overlayRafRef.current = requestAnimationFrame(() => {
      overlayRebuildRef.current();
    });
  }, [candles, markers]);

  return (
    <div className="tv-like-candles-wrapper dark-candles">
      <div className="tv-like-candles" ref={rootRef} />
      <svg className="tv-like-overlay" preserveAspectRatio="none">
        <defs>
          <filter id="triangleGlow">
            <feGaussianBlur stdDeviation="1.1" result="coloredBlur" />
            <feMerge>
              <feMergeNode in="coloredBlur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>
        {overlayTriangles.map((point, idx) => {
          const size = 9;
          const points =
            point.side === "buy"
              ? `${point.x},${point.y} ${point.x - size},${point.y + size * 1.8} ${point.x + size},${point.y + size * 1.8}`
              : `${point.x},${point.y} ${point.x - size},${point.y - size * 1.8} ${point.x + size},${point.y - size * 1.8}`;
          return (
            <polygon
              key={`${idx}-${point.x}-${point.y}`}
              points={points}
              fill={point.color}
              filter="url(#triangleGlow)"
            />
          );
        })}
      </svg>
    </div>
  );
}

function ChartWrapper({ children, onWheel, onDoubleClick }) {
  return (
    <div className="chart-wrap" onWheel={onWheel} onDoubleClick={onDoubleClick}>
      <ResponsiveContainer width="100%" height="100%">
        {children}
      </ResponsiveContainer>
    </div>
  );
}
