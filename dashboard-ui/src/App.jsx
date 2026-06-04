import { forwardRef, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import { WidthProvider, Responsive } from "react-grid-layout";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { createChart } from "lightweight-charts";
import "react-grid-layout/css/styles.css";
import "react-resizable/css/styles.css";
import MarketTimelineChart from "./charts/MarketTimelineChart";
import { useDashboardData as useDashboardDataV2, useMarketOHLC as useMarketOHLCV2, useMarketMidprice } from "./hooks/useDashboardData";
import {
  buildExecutionMarkers as buildExecutionMarkersV2,
  buildMarketTimelineSeries as buildMarketTimelineSeriesV2,
  buildMarketSortedSeries as buildMarketSortedSeriesV2,
  buildEpisodePnL as buildEpisodePnLV2,
  buildSeries as buildSeriesV2,
  buildValidationSeries as buildValidationSeriesV2,
  buildPpoSeries as buildPpoSeriesV2,
  summarizeValidationSeries as summarizeValidationSeriesV2,
  summarizePpoSeries as summarizePpoSeriesV2,
  lttbDownsample as lttbDownsampleV2,
  summarizeEpisodePnL as summarizeEpisodePnLV2,
} from "./utils/chartData";

const ResponsiveGridLayout = WidthProvider(Responsive);
const LAYOUT_STORAGE_PREFIX = "mmrl-dashboard-layouts-v6:";
const ACTIVE_TAB_STORAGE_KEY = "mmrl-dashboard-active-tab-v1";
const ACTIVE_PAGE_STORAGE_KEY = "mmrl-dashboard-active-page-v1";
const ACTIVE_THEME_STORAGE_KEY = "mmrl-dashboard-theme-v1";
const SIDEBAR_COLLAPSED_STORAGE_KEY = "mmrl-dashboard-sidebar-collapsed-v1";
const THEMES = [
  { id: "dark", label: "Dark theme" },
  { id: "neutral", label: "Neutral theme" },
  { id: "light", label: "Light theme" },
];
const PAGES = [
  { id: "dashboard", label: "Live Dashboard", description: "Market data and training stream", thumb: "L" },
  { id: "backtest", label: "Baseline Backtest", description: "Parameter grids and test-period reports", thumb: "B" },
];
const TABS = [
  { id: "data", label: "Data View" },
  { id: "training", label: "Training" },
];

const DEFAULT_LAYOUTS_BY_TAB = {
  data: {
    lg: [
      { i: "stats_data", x: 0, y: 0, w: 12, h: 3, minH: 3 },
      { i: "exchange_candles", x: 0, y: 3, w: 12, h: 8, minH: 6 },
      { i: "market_timeline", x: 0, y: 11, w: 12, h: 14, minH: 10 },
    ],
  },
  training: {
    lg: [
      { i: "stats_train", x: 0, y: 0, w: 12, h: 5, minH: 4 },
      { i: "pnl", x: 0, y: 5, w: 8, h: 6, minH: 5 },
      { i: "inventory", x: 8, y: 5, w: 4, h: 6, minH: 5 },
      { i: "ep_pnl", x: 0, y: 11, w: 12, h: 5, minH: 4 },
      { i: "reward", x: 0, y: 16, w: 12, h: 5, minH: 4 },
      { i: "quote_spread", x: 0, y: 21, w: 6, h: 5, minH: 4 },
      { i: "fills", x: 6, y: 21, w: 6, h: 5, minH: 4 },
      { i: "exec", x: 0, y: 26, w: 12, h: 5, minH: 4 },
      { i: "val_pnl", x: 0, y: 31, w: 12, h: 5, minH: 4 },
      { i: "ppo_loss", x: 0, y: 36, w: 6, h: 5, minH: 4 },
      { i: "ppo_policy", x: 6, y: 36, w: 6, h: 5, minH: 4 },
      { i: "ppo_actions", x: 0, y: 41, w: 6, h: 5, minH: 4 },
      { i: "ppo_lr", x: 6, y: 41, w: 6, h: 5, minH: 4 },
    ],
  },
};

const CANDLE_INTERVALS = [
  { id: 1, label: "1s" },
  { id: 5, label: "5s" },
  { id: 15, label: "15s" },
  { id: 60, label: "1m" },
  { id: 300, label: "5m" },
  { id: 600, label: "10m" },
  { id: 1800, label: "30m" },
  { id: 3600, label: "1h" },
  { id: 10800, label: "3h" },
];
const MIN_ZOOM_SPAN_SEC = 8;
const ZOOM_STEP = 0.16;
const MAX_CANDLE_EXECUTION_MARKERS = 700;
const MAX_CANDLE_EXECUTION_LABELS = 220;
const CHART_GRID_COLOR = "rgba(120, 140, 170, 0.16)";
const CHART_AXIS_COLOR = "rgba(120, 140, 170, 0.35)";
const AXIS_TICK_STYLE = { fill: "#9aa4b2", fontSize: 11 };
const LEGEND_STYLE = { color: "#9aa4b2", fontSize: 11 };
const TOOLTIP_CONTENT_STYLE = {
  backgroundColor: "rgba(11, 18, 32, 0.96)",
  border: "1px solid rgba(120, 140, 170, 0.35)",
  borderRadius: 10,
  color: "#e5edf8",
};
const TOOLTIP_LABEL_STYLE = { color: "#e5edf8", fontWeight: 700 };
const TOOLTIP_ITEM_STYLE = { color: "#cbd5e1" };
const CHART_COLORS = {
  buy: "rgba(0, 212, 42, 0.82)",
  sell: "rgba(255, 53, 53, 0.82)",
  buyStrong: "rgba(11, 153, 1, 0.9)",
  sellStrong: "rgba(214, 0, 0, 0.9)",
  inventory: "rgba(132, 132, 132, 0.9)",
  quoteSpread: "#d6b04c",
  marketSpread: "#6ea8d8",
  reward: "#9b8bd3",
  pnlScore: "#70b8a0",
  exposure: "#d17878",
  idle: "#c98955",
  neutral: "#8f9bad",
  requestedFill: "rgba(143, 155, 173, 0.18)",
  executedFill: "rgba(112, 184, 160, 0.18)",
};

function loadSavedLayouts(tabId) {
  const fallback = DEFAULT_LAYOUTS_BY_TAB[tabId] ?? DEFAULT_LAYOUTS_BY_TAB.data;
  if (typeof window === "undefined") {
    return fallback;
  }
  try {
    const raw = window.localStorage.getItem(`${LAYOUT_STORAGE_PREFIX}${tabId}`);
    if (!raw) {
      return fallback;
    }
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") {
      return fallback;
    }
    return parsed;
  } catch {
    return fallback;
  }
}

function loadActiveTab() {
  if (typeof window === "undefined") {
    return TABS[0].id;
  }
  try {
    const raw = window.localStorage.getItem(ACTIVE_TAB_STORAGE_KEY);
    if (raw && TABS.some((tab) => tab.id === raw)) {
      return raw;
    }
  } catch {
    // ignore
  }
  return TABS[0].id;
}

function loadActivePage() {
  if (typeof window === "undefined") {
    return PAGES[0].id;
  }
  try {
    const raw = window.localStorage.getItem(ACTIVE_PAGE_STORAGE_KEY);
    if (raw && PAGES.some((page) => page.id === raw)) {
      return raw;
    }
  } catch {
    // ignore
  }
  return PAGES[0].id;
}

function loadActiveTheme() {
  if (typeof window === "undefined") {
    return THEMES[0].id;
  }
  try {
    const raw = window.localStorage.getItem(ACTIVE_THEME_STORAGE_KEY);
    if (raw && THEMES.some((theme) => theme.id === raw)) {
      return raw;
    }
  } catch {
    // ignore
  }
  return THEMES[0].id;
}

function loadSidebarCollapsed() {
  if (typeof window === "undefined") {
    return false;
  }
  try {
    return window.localStorage.getItem(SIDEBAR_COLLAPSED_STORAGE_KEY) === "true";
  } catch {
    return false;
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

function formatDuration(seconds) {
  const totalSeconds = Math.max(0, Math.round(Number(seconds) || 0));
  const minutes = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  if (minutes >= 60) {
    const hours = Math.floor(minutes / 60);
    const mins = minutes % 60;
    return `${hours}h ${mins}m`;
  }
  if (minutes > 0) {
    return `${minutes}m ${secs}s`;
  }
  return `${secs}s`;
}

function estimateBacktestEta(job) {
  const progress = job?.progress;
  if (!progress || job?.status !== "running") {
    return null;
  }
  const current = Number(progress.current);
  const total = Number(progress.total);
  const createdAt = Number(job.created_at);
  if (!Number.isFinite(current) || !Number.isFinite(total) || !Number.isFinite(createdAt) || current <= 0 || total <= current) {
    return null;
  }
  const elapsed = Date.now() / 1000 - createdAt;
  if (elapsed <= 0) {
    return null;
  }
  return formatDuration((elapsed / current) * (total - current));
}

function formatBacktestError(error) {
  if (!error) {
    return null;
  }
  const detail = String(error).replace(/^Error:\s*/i, "").trim();
  if (/^HTTP\s+500$/i.test(detail)) {
    return {
      title: "Backtest server error",
      detail: "HTTP 500. Check the Python server output for the underlying traceback.",
    };
  }
  if (/^HTTP\s+\d+$/i.test(detail)) {
    return {
      title: "Backtest request failed",
      detail,
    };
  }
  return {
    title: "Backtest error",
    detail,
  };
}

function splitStrategyAxisLabel(value) {
  const label = String(value || "");
  const match = label.match(/^([^()]+)\((.*)\)$/);
  if (!match) {
    return [label];
  }
  const name = match[1].replace(/([a-z])([A-Z])/g, "$1 $2");
  const params = match[2].replace(/,/g, ", ");
  return [name, params];
}

function truncateAxisLine(value, maxLength = 34) {
  if (value.length <= maxLength) {
    return value;
  }
  return `${value.slice(0, maxLength - 3)}...`;
}

function StrategyAxisTick({ x, y, payload }) {
  const lines = splitStrategyAxisLabel(payload?.value).slice(0, 2);
  return (
    <g transform={`translate(${x},${y})`}>
      <text textAnchor="middle" fill={AXIS_TICK_STYLE.fill} fontSize={10}>
        {lines.map((line, index) => (
          <tspan key={index} x={0} dy={index === 0 ? 12 : 13}>
            {truncateAxisLine(line)}
          </tspan>
        ))}
      </text>
    </g>
  );
}

function BacktestErrorAlert({ error }) {
  const formatted = formatBacktestError(error);
  if (!formatted) {
    return null;
  }
  return (
    <div className="inline-alert error" role="alert">
      <span className="inline-alert-icon">!</span>
      <span>
        <strong>{formatted.title}</strong>
        <small>{formatted.detail}</small>
      </span>
    </div>
  );
}

function BacktestCompletionToast({ toast, onDismiss }) {
  if (!toast) {
    return null;
  }
  return (
    <div className="toast-stack" aria-live="polite" aria-atomic="true">
      <div className="corner-toast success" role="status">
        <span className="corner-toast-icon" aria-hidden="true">✓</span>
        <span className="corner-toast-copy">
          <strong>{toast.title}</strong>
          <small>{toast.detail}</small>
        </span>
        <button type="button" className="corner-toast-close" onClick={onDismiss} aria-label="Dismiss notification">
          ×
        </button>
      </div>
    </div>
  );
}

function readCssVar(element, name, fallback) {
  if (!element || typeof window === "undefined") {
    return fallback;
  }
  const frame = element.closest(".app-frame") || document.documentElement;
  const value = window.getComputedStyle(frame).getPropertyValue(name).trim();
  return value || fallback;
}

function getLightweightChartTheme(element) {
  return {
    background: readCssVar(element, "--chart-bg", "#070b12"),
    text: readCssVar(element, "--muted", "#9aa4b2"),
    grid: readCssVar(element, "--chart-grid", "rgba(120, 140, 170, 0.16)"),
    axis: readCssVar(element, "--chart-axis", "rgba(120, 140, 170, 0.35)"),
    line: readCssVar(element, "--chart-line", "#aeb8c4"),
  };
}

function getTimeBounds(series, timeKey = "timeSec") {
  if (!Array.isArray(series) || series.length === 0) {
    return null;
  }
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const row of series) {
    const t = Number(row[timeKey]);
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

function useIndependentTimeZoom(series, timeKey = "timeSec") {
  const bounds = useMemo(() => getTimeBounds(series, timeKey), [series, timeKey]);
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

// fetches the full market OHLC from all training CSV files via /api/market-ohlc.
function useMarketOHLC(intervalSec) {
  const [candles, setCandles] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);

    async function fetchOHLC() {
      try {
        const res = await fetch(`/api/market-ohlc?split=train&interval=${intervalSec}`);
        if (!res.ok) return;
        const data = await res.json();
        if (!cancelled) {
          setCandles(data.candles || []);
          setLoading(false);
        }
      } catch (_e) {
        if (!cancelled) setLoading(false);
      }
    }

    fetchOHLC();
    return () => { cancelled = true; };
  }, [intervalSec]);

  return { candles, loading };
}

//keep only the run_id with the latest ts (avoids interleaved multi-process PnL jumps)
function filterToActiveRun(events) {
  if (!Array.isArray(events) || events.length === 0) return events;

  const hasRunId = events.some((e) => e.run_id != null);

  if (hasRunId) {
    const latestTsByRunId = new Map();
    for (const e of events) {
      const rid = e.run_id;
      if (rid == null) continue;
      const ts = Number(e.ts ?? 0);
      if (!latestTsByRunId.has(rid) || ts > latestTsByRunId.get(rid)) {
        latestTsByRunId.set(rid, ts);
      }
    }
    if (latestTsByRunId.size === 0) return events;
    let activeRunId = null;
    let maxTs = -Infinity;
    for (const [rid, ts] of latestTsByRunId) {
      if (ts > maxTs) { maxTs = ts; activeRunId = rid; }
    }
    return events.filter((e) => e.run_id === activeRunId);
  }

  //legacy fallback: no run_id in file
  const sorted = [...events].sort((a, b) => Number(a.ts ?? 0) - Number(b.ts ?? 0));
  const THRESHOLD = 1000;
  let maxIdx = -1;
  const result = [];
  for (const e of sorted) {
    const idx = Number(e.stream_idx ?? -1);
    if (!Number.isFinite(idx) || idx < 0) {
      result.push(e);
      continue;
    }
    if (idx >= maxIdx - THRESHOLD) {
      result.push(e);
      if (idx > maxIdx) maxIdx = idx;
    }
    // else: event belongs to a parallel lagging stream — discard
  }
  return result;
}

function buildSeries(events) {
  if (!Array.isArray(events) || events.length === 0) {
    return [];
  }

  const singleRun = filterToActiveRun(events);

  const sorted = [...singleRun].sort((a, b) => {
    const at = Number(a.ts ?? 0);
    const bt = Number(b.ts ?? 0);
    return at - bt;
  });

  let fallbackSeq = -1;
  let fallbackTime = 0;
  let episodeOffsetPnl = 0;
  let lastEpisodeKey = null;
  let lastEpisodePnl = 0;
  return sorted.map((event) => {
    const episodeKey =
      event?.episode_id === null || event?.episode_id === undefined
        ? null
        : String(event.episode_id);
    if (episodeKey !== null && lastEpisodeKey !== null && episodeKey !== lastEpisodeKey) {
      episodeOffsetPnl += lastEpisodePnl;
      lastEpisodePnl = 0;
    }
    if (episodeKey !== null) {
      lastEpisodeKey = episodeKey;
    }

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
    const pnlValue = Number(event.pnl);
    const eventCumulativePnlValue = Number(event.cumulative_pnl);
    if (Number.isFinite(pnlValue)) {
      lastEpisodePnl = pnlValue;
    }
    const cumulativePnl = Number.isFinite(eventCumulativePnlValue)
      ? eventCumulativePnlValue
      : episodeOffsetPnl + (Number.isFinite(pnlValue) ? pnlValue : 0);

    // Real market timestamp (UTC epoch seconds) coming from the dataset row.
    const dataTsRaw = Number(event.data_ts);
    const marketTimeSec =
      Number.isFinite(dataTsRaw) && dataTsRaw > 0 ? dataTsRaw : null;

    const marketAsk = Number(event.market_ask);
    const marketBid = Number(event.market_bid);
    const marketSpread =
      Number.isFinite(marketAsk) && Number.isFinite(marketBid)
        ? marketAsk - marketBid
        : null;

    const agentBid = Number(event.agent_bid);
    const agentAsk = Number(event.agent_ask);
    const quotedSpread =
      event.quote_bid && event.quote_ask &&
      Number.isFinite(agentBid) && Number.isFinite(agentAsk)
        ? agentAsk - agentBid
        : null;

    return {
      ...event,
      seq: fallbackSeq,
      timeSec: fallbackTime,
      marketTimeSec,
      market_spread: marketSpread,
      quoted_spread: quotedSpread,
      cumulative_pnl: cumulativePnl,
      buyExecCount: (event.executed_trades || []).filter((trade) => String(trade.side).toLowerCase() === "buy").length,
      sellExecCount: (event.executed_trades || []).filter((trade) => String(trade.side).toLowerCase() === "sell").length,
    };
  });
}

function lttbDownsample(series, maxPoints, yKey) {
  if (!Array.isArray(series) || series.length <= maxPoints) return series;
  if (maxPoints < 3) return [series[0], series[series.length - 1]];

  const sampled = [series[0]];
  const bucketSize = (series.length - 2) / (maxPoints - 2);

  let lastPicked = 0;

  for (let i = 0; i < maxPoints - 2; i += 1) {
    const nextBucketStart = Math.floor((i + 1) * bucketSize) + 1;
    const nextBucketEnd = Math.min(Math.floor((i + 2) * bucketSize) + 1, series.length);

    let avgX = 0;
    let avgY = 0;
    const nextBucketLen = nextBucketEnd - nextBucketStart;
    for (let j = nextBucketStart; j < nextBucketEnd; j += 1) {
      avgX += j;
      avgY += Number(series[j][yKey]) || 0;
    }
    avgX /= nextBucketLen;
    avgY /= nextBucketLen;

    const curBucketStart = Math.floor(i * bucketSize) + 1;
    const curBucketEnd = nextBucketStart;

    const ax = lastPicked;
    const ay = Number(series[lastPicked][yKey]) || 0;

    let maxArea = -1;
    let maxAreaIdx = curBucketStart;

    for (let j = curBucketStart; j < curBucketEnd; j += 1) {
      const bx = j;
      const by = Number(series[j][yKey]) || 0;
      const area = Math.abs((ax - avgX) * (by - ay) - (ax - bx) * (avgY - ay)) * 0.5;
      if (area > maxArea) {
        maxArea = area;
        maxAreaIdx = j;
      }
    }

    sampled.push(series[maxAreaIdx]);
    lastPicked = maxAreaIdx;
  }

  sampled.push(series[series.length - 1]);
  return sampled;
}

function buildMarketSortedSeries(series, valueKeys) {
  if (!Array.isArray(series) || series.length === 0) return [];
  const filtered = series.filter((row) => {
    const t = Number(row.marketTimeSec);
    return Number.isFinite(t) && t > 0;
  });
  if (filtered.length === 0) return [];

  const byTime = new Map();
  for (const row of filtered) {
    const t = Number(row.marketTimeSec);
    if (!byTime.has(t)) {
      byTime.set(t, row);
    }
  }
  const sorted = Array.from(byTime.values()).sort(
    (a, b) => Number(a.marketTimeSec) - Number(b.marketTimeSec)
  );

  const result = [];
  let prevEp = null;
  let prevTime = null;
  for (const row of sorted) {
    const ep =
      row.episode_id === null || row.episode_id === undefined
        ? null
        : String(row.episode_id);
    const t = Number(row.marketTimeSec);
    if (
      prevEp !== null &&
      ep !== null &&
      prevEp !== ep &&
      prevTime !== null &&
      t > prevTime
    ) {
      const gap = { marketTimeSec: prevTime + (t - prevTime) / 2 };
      for (const key of valueKeys) gap[key] = null;
      result.push(gap);
    }
    result.push(row);
    prevEp = ep ?? prevEp;
    prevTime = t;
  }
  return result;
}

// one bar per episode summarising the bot's net PnL during that episode
function buildEpisodePnL(series) {
  const byEp = new Map();
  for (const row of series) {
    if (row.episode_id === null || row.episode_id === undefined) continue;
    const seq = Number(row.seq);
    const pnlRaw = Number(row.pnl);
    if (!Number.isFinite(seq) || !Number.isFinite(pnlRaw)) continue;
    const key = String(row.episode_id);
    const existing = byEp.get(key);
    if (!existing || seq > existing.seq) {
      byEp.set(key, {
        episode_id: row.episode_id,
        episode_label: Number(row.episode_id),
        pnl: pnlRaw,
        seq,
      });
    }
  }
  return Array.from(byEp.values()).sort(
    (a, b) => a.episode_label - b.episode_label
  );
}

function summarizeEpisodePnL(items) {
  if (!Array.isArray(items) || items.length === 0) {
    return { total: 0, positive: 0, negative: 0, neutral: 0, mean: 0, winRate: 0 };
  }
  let positive = 0;
  let negative = 0;
  let neutral = 0;
  let sum = 0;
  for (const it of items) {
    sum += it.pnl;
    if (it.pnl > 0) positive += 1;
    else if (it.pnl < 0) negative += 1;
    else neutral += 1;
  }
  const total = items.length;
  const decisive = positive + negative;
  return {
    total,
    positive,
    negative,
    neutral,
    mean: sum / total,
    winRate: decisive === 0 ? 0 : positive / decisive,
  };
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

  // prefer real market time when available; fall back to the synthetic training-time axis for legacy events without data_ts
  const pickTime = (row) => {
    const market = Number(row.marketTimeSec);
    if (Number.isFinite(market) && market > 0) {
      return market;
    }
    const t = Number(row.timeSec);
    return Number.isFinite(t) ? t : null;
  };

  for (const row of series) {
    const mid = Number(row.mid_price);
    const t = pickTime(row);
    if (!Number.isFinite(mid) || t === null) {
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

  // dedupe trades that look identical across overlapping episodes
  const seenTrades = new Set();
  for (const row of series) {
    const t = pickTime(row);
    if (t === null) {
      continue;
    }
    const bucketTime = Math.floor(t / safeInterval) * safeInterval;
    const candle = candleByTime.get(bucketTime);
    if (!candle) {
      continue;
    }
    for (const trade of row.executed_trades || []) {
      const price = Number(trade.price);
      const volume = Number(trade.volume);
      if (!Number.isFinite(price)) {
        continue;
      }
      const side = String(trade.side || "").toLowerCase();
      if (side !== "buy" && side !== "sell") {
        continue;
      }
      const tradeTime = Number(trade.data_ts);
      const executionTime = Number.isFinite(tradeTime) && tradeTime > 0 ? tradeTime : t;
      const dedupeKey = `${executionTime}:${side}:${price}:${Number.isFinite(volume) ? volume : "?"}`;
      if (seenTrades.has(dedupeKey)) {
        continue;
      }
      seenTrades.add(dedupeKey);
      markerDrafts.push({ time: executionTime, candleTime: candle.time, side, price });
    }
  }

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
      candleTime: draft.candleTime,
      price: draft.price,
      position: isBuy ? "belowBar" : "aboveBar",
      color: isBuy
        ? `rgba(74, 222, 128, ${Math.min(alpha, 0.82).toFixed(3)})`
        : `rgba(248, 113, 113, ${Math.min(alpha, 0.82).toFixed(3)})`,
      side: draft.side,
    });
  }

  return { candles: candleRows, markers };
}

export default function App() {
  const [activePage, setActivePage] = useState(() => loadActivePage());
  const [activeTheme, setActiveTheme] = useState(() => loadActiveTheme());
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(() => loadSidebarCollapsed());
  const [activeTab, setActiveTab] = useState(() => loadActiveTab());
  const [layoutsByTab, setLayoutsByTab] = useState(() => ({
    data: loadSavedLayouts("data"),
    training: loadSavedLayouts("training"),
  }));
  const [limit, setLimit] = useState(-1);
  const [candleIntervalSec, setCandleIntervalSec] = useState(5);
  const snapshotLimit = activeTab === "data" ? 3000 : limit;
  const {
    chartSeries,
    episodePnL,
    executionMarkers,
    validationEvents,
    ppoEvents,
    latestEvent,
    summary,
    totalEvents,
    isConnected,
    isLoading,
    syncProgress,
    error,
  } = useDashboardDataV2(snapshotLimit);
  const parallelRunCount = useMemo(() => {
    return latestEvent?.run_id != null ? 1 : 0;
  }, [latestEvent]);
  const series = chartSeries;

  const { candles: marketOhlcCandles, loading: marketOhlcLoading } = useMarketOHLCV2(candleIntervalSec);
  const { rows: rawMidRows, loading: rawMidLoading } = useMarketMidprice("train", 10000);
  const { candles: eventCandles, markers: eventCandleMarkers } = useMemo(
    () => buildCandles(series, candleIntervalSec),
    [series, candleIntervalSec]
  );
  const candles = marketOhlcCandles.length > 0 ? marketOhlcCandles : eventCandles;
  const marketTimelineRows = useMemo(() => buildMarketTimelineSeriesV2(series), [series]);
  const spreadSeries = useMemo(
    () => lttbDownsampleV2(
      buildMarketSortedSeriesV2(series, ["market_spread", "quoted_spread"]),
      3000,
      "market_spread",
      "marketTimeSec"
    ),
    [series]
  );
  const episodeSummary = useMemo(() => summarizeEpisodePnLV2(episodePnL), [episodePnL]);
  const validationSeries = useMemo(() => buildValidationSeriesV2(validationEvents), [validationEvents]);
  const validationSummary = useMemo(() => summarizeValidationSeriesV2(validationSeries), [validationSeries]);
  const ppoSeries = useMemo(() => buildPpoSeriesV2(ppoEvents), [ppoEvents]);
  const ppoSummary = useMemo(() => summarizePpoSeriesV2(ppoSeries), [ppoSeries]);
  const pnlSeries = series;
  const inventorySeriesDown = series;
  const rewardSeriesDown = series;
  const fillsSeriesDown = series;
  const execSeriesDown = series;
  const candleIntervalLabel = useMemo(
    () => CANDLE_INTERVALS.find((item) => item.id === candleIntervalSec)?.label ?? `${candleIntervalSec}s`,
    [candleIntervalSec]
  );

  const latest = summary || null;
  const latestPoint = series.length > 0 ? series[series.length - 1] : null;
  const latestSeq = latestPoint ? latestPoint.seq : "n/a";
  const latestMid = latestPoint ? formatNumber(latestPoint.mid_price, 2) : "n/a";
  const latestSpread = latestPoint
    ? formatNumber(latestPoint.market_spread, 2)
    : "n/a";
  const marketCoverageStart = useMemo(() => {
    for (const row of series) {
      if (Number.isFinite(Number(row.marketTimeSec)) && row.marketTimeSec > 0) {
        return formatTimeTick(row.marketTimeSec);
      }
    }
    return "n/a";
  }, [series]);
  const marketCoverageEnd = useMemo(() => {
    for (let i = series.length - 1; i >= 0; i -= 1) {
      const row = series[i];
      if (Number.isFinite(Number(row.marketTimeSec)) && row.marketTimeSec > 0) {
        return formatTimeTick(row.marketTimeSec);
      }
    }
    return "n/a";
  }, [series]);
  const pnlZoom = useIndependentTimeZoom(series);
  const fillsZoom = useIndependentTimeZoom(series);
  const execZoom = useIndependentTimeZoom(series);
  const inventoryZoom = useIndependentTimeZoom(series);
  const rewardZoom = useIndependentTimeZoom(series);
  const spreadZoom = useIndependentTimeZoom(series, "marketTimeSec");
  const candlesChartRef = useRef(null);

  const handleLayoutChange = useCallback(
    (_currentLayout, allLayouts) => {
      setLayoutsByTab((prev) => ({ ...prev, [activeTab]: allLayouts }));
    },
    [activeTab]
  );

  useEffect(() => {
    try {
      for (const tab of TABS) {
        const value = layoutsByTab[tab.id];
        if (value) {
          window.localStorage.setItem(
            `${LAYOUT_STORAGE_PREFIX}${tab.id}`,
            JSON.stringify(value)
          );
        }
      }
    } catch {
      // Ignore storage write errors (private mode/quota).
    }
  }, [layoutsByTab]);

  useEffect(() => {
    try {
      window.localStorage.setItem(ACTIVE_TAB_STORAGE_KEY, activeTab);
    } catch {
      // Ignore storage write errors.
    }
  }, [activeTab]);

  useEffect(() => {
    try {
      window.localStorage.setItem(ACTIVE_PAGE_STORAGE_KEY, activePage);
    } catch {
      // Ignore storage write errors.
    }
  }, [activePage]);

  useEffect(() => {
    try {
      window.localStorage.setItem(ACTIVE_THEME_STORAGE_KEY, activeTheme);
    } catch {
      // Ignore storage write errors.
    }
  }, [activeTheme]);

  useEffect(() => {
    try {
      window.localStorage.setItem(SIDEBAR_COLLAPSED_STORAGE_KEY, String(isSidebarCollapsed));
    } catch {
      // Ignore storage write errors.
    }
  }, [isSidebarCollapsed]);

  const dataViewReady = marketOhlcCandles.length > 0 || rawMidRows.length > 0;
  const dataViewLoading = marketOhlcLoading || rawMidLoading;
  const statusLabel = activeTab === "data"
    ? (dataViewLoading ? "loading" : dataViewReady ? "ready" : "offline")
    : (isLoading ? "loading" : isConnected ? "live" : "offline");
  const statusClass = activeTab === "data"
    ? (dataViewLoading ? "warn" : dataViewReady ? "ok" : "bad")
    : (isLoading ? "warn" : isConnected ? "ok" : "bad");

  const activeThemeLabel = THEMES.find((theme) => theme.id === activeTheme)?.label ?? "Theme";
  const cycleTheme = useCallback(() => {
    setActiveTheme((currentTheme) => {
      const currentIndex = THEMES.findIndex((theme) => theme.id === currentTheme);
      return THEMES[(currentIndex + 1 + THEMES.length) % THEMES.length].id;
    });
  }, []);

  return (
    <div className={`app-frame${isSidebarCollapsed ? " sidebar-collapsed" : ""}`} data-theme={activeTheme}>
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div>
            <span>MMRL</span>
            <strong>Control Center</strong>
          </div>
        </div>
        <button
          type="button"
          className="sidebar-collapse-button"
          onClick={() => setIsSidebarCollapsed((value) => !value)}
          aria-label={isSidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
          title={isSidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          {isSidebarCollapsed ? "›" : "‹"}
        </button>
        <nav className="side-nav" aria-label="Main navigation">
          {PAGES.map((page) => (
            <button
              key={page.id}
              type="button"
              className={`side-nav-item${activePage === page.id ? " active" : ""}`}
              onClick={() => setActivePage(page.id)}
            >
              <span className="side-nav-thumb" aria-hidden="true">
                {page.thumb}
              </span>
              <span className="side-nav-copy">
                <span>{page.label}</span>
                <small>{page.description}</small>
              </span>
            </button>
          ))}
        </nav>
      </aside>
      <main className="app-shell">
      <header className="topbar">
        <div className="topbar-left">
          <h1>{activePage === "backtest" ? "Baseline Backtest" : "MMRL Dashboard"}</h1>
          {activePage === "dashboard" && (
            <nav className="tab-bar" role="tablist">
              {TABS.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={activeTab === tab.id}
                  className={`tab-button${activeTab === tab.id ? " active" : ""}`}
                  onClick={() => setActiveTab(tab.id)}
                >
                  {tab.label}
                </button>
              ))}
            </nav>
          )}
        </div>
        <div className="topbar-actions">
          {activePage === "dashboard" && (
            <div className="topbar-controls">
              <label htmlFor="point-limit">Window:</label>
              <select id="point-limit" value={limit} onChange={(event) => setLimit(Number(event.target.value))}>
                <option value={-1}>All points</option>
                <option value={1000}>1k points</option>
                <option value={3000}>3k points</option>
                <option value={6000}>6k points</option>
                <option value={12000}>12k points</option>
              </select>
              {activeTab === "data" && (
                <>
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
                </>
              )}
              <span className={`status-pill ${statusClass}`}>
                {statusLabel}
              </span>
            </div>
          )}
          <button
            type="button"
            className={`theme-toggle theme-${activeTheme}`}
            onClick={cycleTheme}
            aria-label={`Switch theme. Current: ${activeThemeLabel}`}
            title={activeThemeLabel}
          >
            <span className="theme-glyph" aria-hidden="true" />
          </button>
        </div>
      </header>

      {activePage === "dashboard" && activeTab === "training" && isLoading && (
        <div className="banner warning">
          Загрузка данных тренировки…
          {syncProgress > 0 && syncProgress < 1
            ? ` (${Math.round(syncProgress * 100)}%)`
            : totalEvents > 0
              ? ` (${totalEvents.toLocaleString()} шагов в истории)`
              : ""}
        </div>
      )}

      {activePage === "dashboard" && activeTab === "data" && dataViewLoading && (
        <div className="banner warning">
          Загрузка рыночных данных…
        </div>
      )}

      {activePage === "dashboard" && activeTab === "data" && !dataViewLoading && !dataViewReady && (
        <div className="banner warning">
          Рыночные данные недоступны. Запусти `python src/dashboard_server.py --data-config config/data/data.yaml`.
        </div>
      )}

      {activePage === "dashboard" && activeTab === "training" && !isConnected && !isLoading && (
        <div className="banner warning">
          API недоступен. Запусти `python src/dashboard_server.py` и симуляцию с `env.dashboard_enabled=true`.
          {error ? ` (${error})` : ""}
        </div>
      )}

      {activePage === "dashboard" && isConnected && parallelRunCount > 1 && (
        <div className="banner warning">
          Обнаружено {parallelRunCount} параллельных тренировочных процесса, пишущих в один файл — отображается только активный.
          Останови лишние процессы чтобы избежать артефактов на графиках.
        </div>
      )}

      {activePage === "backtest" && <BacktestPage />}

      {activePage === "dashboard" && (
      <ResponsiveGridLayout
        key={activeTab}
        className="layout"
        layouts={layoutsByTab[activeTab] ?? DEFAULT_LAYOUTS_BY_TAB[activeTab]}
        breakpoints={{ lg: 1200, md: 996, sm: 768, xs: 480, xxs: 0 }}
        cols={{ lg: 12, md: 10, sm: 6, xs: 4, xxs: 2 }}
        rowHeight={42}
        margin={[12, 12]}
        onLayoutChange={handleLayoutChange}
        draggableHandle=".panel-title"
      >
        {activeTab === "data" && (
          <section
            key="stats_data"
            className="panel stats-panel"
            data-grid={{ i: "stats_data", x: 0, y: 0, w: 12, h: 3, minH: 3 }}
          >
            <div className="panel-title">Data Overview</div>
            <div className="stats-grid">
              <Metric label="Episode" value={latest?.episode_id ?? "n/a"} />
              <Metric label="Mid Price" value={latestMid} />
              <Metric label="Bid / Ask" value={`${formatNumber(latestPoint?.market_bid, 2)} / ${formatNumber(latestPoint?.market_ask, 2)}`} />
              <Metric label="Spread" value={latestSpread} />
              <Metric label="Coverage Start (UTC)" value={marketCoverageStart} />
              <Metric label="Coverage End (UTC)" value={marketCoverageEnd} />
              <Metric label="Stream Step" value={latestSeq} />
              <Metric label="Trades Total" value={latest?.total_trades ?? 0} />
            </div>
          </section>
        )}

        {activeTab === "data" && (
          <section
            key="exchange_candles"
            className="panel"
            data-grid={{ i: "exchange_candles", x: 0, y: 3, w: 12, h: 8, minH: 6 }}
          >
            <div className="panel-title market-toolbar">
              <strong>Candles</strong>
              <div className="market-toolbar-actions">
                <button type="button" onClick={() => candlesChartRef.current?.fit()}>Fit</button>
              </div>
            </div>
            <ExchangeCandlesChart
              ref={candlesChartRef}
              candles={candles}
              markers={eventCandleMarkers}
              themeId={activeTheme}
              intervalSec={candleIntervalSec}
            />
          </section>
        )}

        {activeTab === "data" && (
          <section
            key="market_timeline"
            className="panel"
            data-grid={{ i: "market_timeline", x: 0, y: 11, w: 12, h: 14, minH: 10 }}
          >
            <MarketTimelineChart
              candles={candles}
              marketRows={marketTimelineRows}
              rawMidRows={rawMidRows}
              executions={executionMarkers}
              themeId={activeTheme}
              intervalLabel={candleIntervalLabel}
            />
          </section>
        )}

        {activeTab === "training" && (
          <section key="stats_train" className="panel stats-panel">
            <div className="panel-title">Training Overview</div>
            <div className="stats-grid">
              <Metric label="Stream Step" value={latestSeq} />
              <Metric label="Episode" value={latest?.episode_id ?? "n/a"} />
              <Metric label="Cum PnL" value={formatNumber(latestPoint?.cumulative_pnl)} />
              <Metric
                label="Profitable Eps"
                value={`${episodeSummary.positive} / ${episodeSummary.total}`}
              />
              <Metric
                label="Win Rate"
                value={`${(episodeSummary.winRate * 100).toFixed(1)}%`}
              />
              <Metric label="Mean Ep PnL" value={formatNumber(episodeSummary.mean)} />
              <Metric label="Inventory" value={formatNumber(latest?.inventory)} />
              <Metric
                label="Last Ep Reward"
                value={formatNumber(latest?.last_ep_reward_sum)}
              />
              <Metric label="Fill Ratio" value={formatNumber(latest?.fill_ratio, 3)} />
              <Metric label="Trades Total" value={latest?.total_trades ?? 0} />
              <Metric label="Buy / Sell" value={`${latest?.buy_trades ?? 0} / ${latest?.sell_trades ?? 0}`} />
              <Metric
                label="Val Mean PnL"
                value={validationSummary.latest_mean_pnl == null ? "n/a" : formatNumber(validationSummary.latest_mean_pnl)}
              />
              <Metric
                label="Val EMA"
                value={validationSummary.latest_ema == null ? "n/a" : formatNumber(validationSummary.latest_ema)}
              />
              <Metric
                label="PPO Updates"
                value={ppoSummary.count > 0 ? ppoSummary.count : "n/a"}
              />
              <Metric
                label="Policy KL"
                value={ppoSummary.latest_kl == null ? "n/a" : formatNumber(ppoSummary.latest_kl, 5)}
              />
              <Metric
                label="Entropy"
                value={ppoSummary.latest_entropy == null ? "n/a" : formatNumber(ppoSummary.latest_entropy, 4)}
              />
            </div>
          </section>
        )}

        {activeTab === "training" && (
          <section key="pnl" className="panel">
            <div className="panel-title market-toolbar">
              <strong>Cumulative PnL</strong>
              <div className="market-toolbar-actions">
                <button type="button" onClick={pnlZoom.resetZoom}>Fit</button>
              </div>
            </div>
            <ChartWrapper onWheel={pnlZoom.onWheel} onDoubleClick={pnlZoom.resetZoom}>
              <LineChart
                data={pnlSeries}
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
                <Line type="monotone" dataKey="cumulative_pnl" name="Cumulative PnL" stroke="#aeb8c4" dot={false} isAnimationActive={false} />
              </LineChart>
            </ChartWrapper>
          </section>
        )}

        {activeTab === "training" && (
          <section key="inventory" className="panel">
            <div className="panel-title market-toolbar">
              <strong>Inventory</strong>
              <div className="market-toolbar-actions">
                <button type="button" onClick={inventoryZoom.resetZoom}>Fit</button>
              </div>
            </div>
            <ChartWrapper onWheel={inventoryZoom.onWheel} onDoubleClick={inventoryZoom.resetZoom}>
              <LineChart
                data={inventorySeriesDown}
                onMouseDown={inventoryZoom.onMouseDown}
                onMouseMove={inventoryZoom.onMouseMove}
                onMouseUp={inventoryZoom.stopPan}
                onMouseLeave={inventoryZoom.stopPan}
              >
                <CartesianGrid stroke={CHART_GRID_COLOR} />
                <XAxis
                  type="number"
                  dataKey="timeSec"
                  domain={inventoryZoom.xDomain}
                  allowDataOverflow
                  axisLine={{ stroke: CHART_AXIS_COLOR }}
                  tickLine={false}
                  tick={AXIS_TICK_STYLE}
                  tickFormatter={formatTimeTick}
                />
                <YAxis axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                <Tooltip labelFormatter={(value) => formatTimeTick(value)} />
                <Legend wrapperStyle={LEGEND_STYLE} />
                <Line type="stepAfter" dataKey="inventory" name="Inventory" stroke={CHART_COLORS.inventory} dot={false} isAnimationActive={false} />
              </LineChart>
            </ChartWrapper>
          </section>
        )}

        {activeTab === "training" && (
          <section key="ep_pnl" className="panel">
            <div className="panel-title">Per-Episode PnL</div>
            <ChartWrapper>
              <BarChart data={episodePnL} margin={{ top: 12, right: 18, bottom: 18, left: 8 }} barCategoryGap="45%">
                <CartesianGrid stroke={CHART_GRID_COLOR} />
                <XAxis
                  dataKey="episode_label"
                  type="number"
                  domain={["dataMin - 1", "dataMax + 1"]}
                  allowDataOverflow={false}
                  axisLine={{ stroke: CHART_AXIS_COLOR }}
                  tickLine={false}
                  tick={AXIS_TICK_STYLE}
                  label={{ value: "Episode", position: "insideBottom", offset: -2, fill: "#9aa4b2", fontSize: 11 }}
                />
                <YAxis axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                <Tooltip
                  labelFormatter={(value) => `Episode ${value}`}
                  formatter={(value) => formatNumber(value)}
                  cursor={false}
                  contentStyle={TOOLTIP_CONTENT_STYLE}
                  labelStyle={TOOLTIP_LABEL_STYLE}
                  itemStyle={TOOLTIP_ITEM_STYLE}
                />
                <ReferenceLine y={0} stroke={CHART_AXIS_COLOR} />
                <Bar dataKey="pnl" name="Episode PnL" barSize={18} maxBarSize={22} isAnimationActive={false}>
                  {episodePnL.map((row) => (
                    <Cell
                      key={`cell-${row.episode_id}`}
                      fill={
                        row.pnl > 0
                          ? CHART_COLORS.buy
                          : row.pnl < 0
                            ? CHART_COLORS.sell
                            : "rgba(148, 163, 184, 0.6)"
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ChartWrapper>
          </section>
        )}

        {activeTab === "training" && (
          <section key="reward" className="panel">
            <div className="panel-title market-toolbar">
              <strong>Reward Decomposition</strong>
              <div className="market-toolbar-actions">
                <button type="button" onClick={rewardZoom.resetZoom}>Fit</button>
              </div>
            </div>
            <ChartWrapper onWheel={rewardZoom.onWheel} onDoubleClick={rewardZoom.resetZoom}>
              <LineChart
                data={rewardSeriesDown}
                onMouseDown={rewardZoom.onMouseDown}
                onMouseMove={rewardZoom.onMouseMove}
                onMouseUp={rewardZoom.stopPan}
                onMouseLeave={rewardZoom.stopPan}
              >
                <CartesianGrid stroke={CHART_GRID_COLOR} />
                <XAxis
                  type="number"
                  dataKey="timeSec"
                  domain={rewardZoom.xDomain}
                  allowDataOverflow
                  axisLine={{ stroke: CHART_AXIS_COLOR }}
                  tickLine={false}
                  tick={AXIS_TICK_STYLE}
                  tickFormatter={formatTimeTick}
                />
                <YAxis axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                <Tooltip labelFormatter={(value) => formatTimeTick(value)} />
                <Legend wrapperStyle={LEGEND_STYLE} />
                <Line type="monotone" dataKey="reward" name="Reward" stroke={CHART_COLORS.reward} dot={false} strokeWidth={1.6} isAnimationActive={false} />
                <Line type="monotone" dataKey="pnl_score" name="PnL Score" stroke={CHART_COLORS.pnlScore} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="exposure_penalty" name="Exposure Pen." stroke={CHART_COLORS.exposure} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="idle_penalty" name="Idle Pen." stroke={CHART_COLORS.idle} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="transaction_cost" name="Tx Cost" stroke={CHART_COLORS.neutral} dot={false} isAnimationActive={false} />
              </LineChart>
            </ChartWrapper>
          </section>
        )}

        {activeTab === "training" && (
          <section key="quote_spread" className="panel">
            <div className="panel-title market-toolbar">
              <strong>Quoted vs Market Spread</strong>
              <div className="market-toolbar-actions">
                <button type="button" onClick={spreadZoom.resetZoom}>Fit</button>
              </div>
            </div>
            <ChartWrapper onWheel={spreadZoom.onWheel} onDoubleClick={spreadZoom.resetZoom}>
              <LineChart
                data={spreadSeries}
                onMouseDown={spreadZoom.onMouseDown}
                onMouseMove={spreadZoom.onMouseMove}
                onMouseUp={spreadZoom.stopPan}
                onMouseLeave={spreadZoom.stopPan}
              >
                <CartesianGrid stroke={CHART_GRID_COLOR} />
                <XAxis
                  type="number"
                  dataKey="marketTimeSec"
                  domain={spreadZoom.xDomain}
                  allowDataOverflow
                  axisLine={{ stroke: CHART_AXIS_COLOR }}
                  tickLine={false}
                  tick={AXIS_TICK_STYLE}
                  tickFormatter={formatTimeTick}
                />
                <YAxis axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                <Tooltip labelFormatter={(value) => formatTimeTick(value)} />
                <Legend wrapperStyle={LEGEND_STYLE} />
                <Line
                  type="monotone"
                  dataKey="market_spread"
                  name="Market Spread"
                  stroke={CHART_COLORS.marketSpread}
                  dot={false}
                  isAnimationActive={false}
                  connectNulls={false}
                />
                <Line
                  type="monotone"
                  dataKey="quoted_spread"
                  name="Bot Quoted Spread"
                  stroke={CHART_COLORS.quoteSpread}
                  dot={false}
                  isAnimationActive={false}
                  connectNulls={false}
                />
              </LineChart>
            </ChartWrapper>
          </section>
        )}

        {activeTab === "training" && (
          <section key="fills" className="panel">
            <div className="panel-title market-toolbar">
              <strong>Fill &amp; Liquidity</strong>
              <div className="market-toolbar-actions">
                <button type="button" onClick={fillsZoom.resetZoom}>Fit</button>
              </div>
            </div>
            <ChartWrapper onWheel={fillsZoom.onWheel} onDoubleClick={fillsZoom.resetZoom}>
              <AreaChart
                data={fillsSeriesDown}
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
                <Area type="monotone" dataKey="step_requested_volume" name="Requested Vol" stroke={CHART_COLORS.neutral} fill={CHART_COLORS.requestedFill} isAnimationActive={false} />
                <Area type="monotone" dataKey="step_executed_volume" name="Executed Vol" stroke={CHART_COLORS.pnlScore} fill={CHART_COLORS.executedFill} isAnimationActive={false} />
                <Line type="monotone" dataKey="step_fill_ratio" name="Fill Ratio" stroke="#7f8b9d" dot={false} isAnimationActive={false} />
              </AreaChart>
            </ChartWrapper>
          </section>
        )}

        {activeTab === "training" && (
          <section key="exec" className="panel">
            <div className="panel-title market-toolbar">
              <strong>Execution Intensity</strong>
              <div className="market-toolbar-actions">
                <button type="button" onClick={execZoom.resetZoom}>Fit</button>
              </div>
            </div>
            <ChartWrapper onWheel={execZoom.onWheel} onDoubleClick={execZoom.resetZoom}>
              <LineChart
                data={execSeriesDown}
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
                <Line type="monotone" dataKey="n_trades_step" name="Trades/Step" stroke="rgba(148, 163, 184, 0.68)" strokeWidth={1.2} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="buyExecCount" name="Buy Count" stroke={CHART_COLORS.buy} strokeWidth={1.9} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="sellExecCount" name="Sell Count" stroke={CHART_COLORS.sell} strokeWidth={1.9} dot={false} isAnimationActive={false} />
              </LineChart>
            </ChartWrapper>
          </section>
        )}

        {activeTab === "training" && (
          <section key="val_pnl" className="panel">
            <div className="panel-title market-toolbar">
              <strong>Validation PnL</strong>
              <div className="market-toolbar-actions">
                <span className="market-subtitle">
                  {validationSummary.count > 0
                    ? `${validationSummary.count} evals · best EMA ${formatNumber(validationSummary.best_ema)}`
                    : "Waiting for validation runs"}
                </span>
              </div>
            </div>
            <ChartWrapper>
              {validationSeries.length === 0 ? (
                <div className="empty-state">
                  Validation metrics appear here every eval_every training episodes on hold-out val data.
                </div>
              ) : (
                <LineChart data={validationSeries} margin={{ top: 12, right: 18, bottom: 18, left: 8 }}>
                  <CartesianGrid stroke={CHART_GRID_COLOR} />
                  <XAxis
                    dataKey="train_episode_id"
                    type="number"
                    domain={["dataMin - 1", "dataMax + 1"]}
                    allowDataOverflow={false}
                    axisLine={{ stroke: CHART_AXIS_COLOR }}
                    tickLine={false}
                    tick={AXIS_TICK_STYLE}
                    label={{ value: "Train Episode", position: "insideBottom", offset: -2, fill: "#9aa4b2", fontSize: 11 }}
                  />
                  <YAxis axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                  <Tooltip
                    labelFormatter={(value) => `Episode ${value}`}
                    formatter={(value, name) => [formatNumber(value), name]}
                    contentStyle={TOOLTIP_CONTENT_STYLE}
                    labelStyle={TOOLTIP_LABEL_STYLE}
                    itemStyle={TOOLTIP_ITEM_STYLE}
                  />
                  <Legend wrapperStyle={LEGEND_STYLE} />
                  <ReferenceLine y={0} stroke={CHART_AXIS_COLOR} />
                  <Line
                    type="monotone"
                    dataKey="val_mean_pnl"
                    name="Val Mean PnL"
                    stroke="#70b8a0"
                    dot={{ r: 3, strokeWidth: 0 }}
                    activeDot={{ r: 5 }}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="val_mean_pnl_ema"
                    name="Val EMA"
                    stroke="#d6b04c"
                    dot={false}
                    strokeWidth={2}
                    isAnimationActive={false}
                  />
                </LineChart>
              )}
            </ChartWrapper>
          </section>
        )}

        {activeTab === "training" && (
          <section key="ppo_loss" className="panel">
            <div className="panel-title market-toolbar">
              <strong>PPO Losses</strong>
              <div className="market-toolbar-actions">
                <span className="market-subtitle">
                  {ppoSummary.count > 0 ? `every ~${4096} env steps` : "Waiting for PPO updates"}
                </span>
              </div>
            </div>
            <ChartWrapper>
              {ppoSeries.length === 0 ? (
                <div className="empty-state">
                  Policy / value losses appear after the first PPO batch update.
                </div>
              ) : (
                <LineChart data={ppoSeries} margin={{ top: 12, right: 18, bottom: 18, left: 8 }}>
                  <CartesianGrid stroke={CHART_GRID_COLOR} />
                  <XAxis
                    dataKey="ppo_updates"
                    type="number"
                    domain={["dataMin - 1", "dataMax + 1"]}
                    axisLine={{ stroke: CHART_AXIS_COLOR }}
                    tickLine={false}
                    tick={AXIS_TICK_STYLE}
                    label={{ value: "PPO Update #", position: "insideBottom", offset: -2, fill: "#9aa4b2", fontSize: 11 }}
                  />
                  <YAxis axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                  <Tooltip
                    labelFormatter={(value) => `Update #${value}`}
                    formatter={(value, name) => [formatNumber(value, 5), name]}
                    contentStyle={TOOLTIP_CONTENT_STYLE}
                  />
                  <Legend wrapperStyle={LEGEND_STYLE} />
                  <Line type="monotone" dataKey="pi_loss" name="Policy Loss" stroke="#d17878" dot={false} isAnimationActive={false} />
                  <Line type="monotone" dataKey="v_loss" name="Value Loss" stroke="#6ea8d8" dot={false} isAnimationActive={false} />
                </LineChart>
              )}
            </ChartWrapper>
          </section>
        )}

        {activeTab === "training" && (
          <section key="ppo_policy" className="panel">
            <div className="panel-title">Policy Health</div>
            <ChartWrapper>
              {ppoSeries.length === 0 ? (
                <div className="empty-state">Entropy, KL divergence, and clip fraction.</div>
              ) : (
                <LineChart data={ppoSeries} margin={{ top: 12, right: 18, bottom: 18, left: 8 }}>
                  <CartesianGrid stroke={CHART_GRID_COLOR} />
                  <XAxis
                    dataKey="ppo_updates"
                    type="number"
                    domain={["dataMin - 1", "dataMax + 1"]}
                    axisLine={{ stroke: CHART_AXIS_COLOR }}
                    tickLine={false}
                    tick={AXIS_TICK_STYLE}
                  />
                  <YAxis yAxisId="left" axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                  <YAxis yAxisId="right" orientation="right" axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                  <Tooltip labelFormatter={(value) => `Update #${value}`} contentStyle={TOOLTIP_CONTENT_STYLE} />
                  <Legend wrapperStyle={LEGEND_STYLE} />
                  <Line yAxisId="left" type="monotone" dataKey="entropy" name="Entropy" stroke="#9b8bd3" dot={false} isAnimationActive={false} />
                  <Line yAxisId="right" type="monotone" dataKey="approx_kl" name="Approx KL" stroke="#d6b04c" dot={false} isAnimationActive={false} />
                  <Line yAxisId="right" type="monotone" dataKey="clip_fraction" name="Clip Frac" stroke="#70b8a0" dot={false} isAnimationActive={false} />
                </LineChart>
              )}
            </ChartWrapper>
          </section>
        )}

        {activeTab === "training" && (
          <section key="ppo_actions" className="panel">
            <div className="panel-title">Action Means (bias / spread)</div>
            <ChartWrapper>
              {ppoSeries.length === 0 ? (
                <div className="empty-state">Mean Beta-policy outputs on each PPO batch.</div>
              ) : (
                <LineChart data={ppoSeries} margin={{ top: 12, right: 18, bottom: 18, left: 8 }}>
                  <CartesianGrid stroke={CHART_GRID_COLOR} />
                  <XAxis dataKey="ppo_updates" type="number" domain={["dataMin - 1", "dataMax + 1"]} axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                  <YAxis domain={[0, 1]} axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                  <Tooltip labelFormatter={(value) => `Update #${value}`} contentStyle={TOOLTIP_CONTENT_STYLE} />
                  <Legend wrapperStyle={LEGEND_STYLE} />
                  <Line type="monotone" dataKey="a1_mean" name="a1 bias" stroke="#70b8a0" dot={false} isAnimationActive={false} />
                  <Line type="monotone" dataKey="a2_mean" name="a2 spread" stroke="#d6b04c" dot={false} isAnimationActive={false} />
                </LineChart>
              )}
            </ChartWrapper>
          </section>
        )}

        {activeTab === "training" && (
          <section key="ppo_lr" className="panel">
            <div className="panel-title">Learning Rate</div>
            <ChartWrapper>
              {ppoSeries.length === 0 ? (
                <div className="empty-state">Adam LR after lr_decay schedule.</div>
              ) : (
                <LineChart data={ppoSeries} margin={{ top: 12, right: 18, bottom: 18, left: 8 }}>
                  <CartesianGrid stroke={CHART_GRID_COLOR} />
                  <XAxis dataKey="ppo_updates" type="number" domain={["dataMin - 1", "dataMax + 1"]} axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                  <YAxis scale="log" domain={["auto", "auto"]} axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                  <Tooltip labelFormatter={(value) => `Update #${value}`} formatter={(v) => [formatNumber(v, 6), "LR"]} contentStyle={TOOLTIP_CONTENT_STYLE} />
                  <Legend wrapperStyle={LEGEND_STYLE} />
                  <Line type="stepAfter" dataKey="learning_rate" name="Learning Rate" stroke="#aeb8c4" dot={false} isAnimationActive={false} />
                </LineChart>
              )}
            </ChartWrapper>
          </section>
        )}
      </ResponsiveGridLayout>
      )}
      </main>
    </div>
  );
}

function valuesToCsv(values) {
  if (!Array.isArray(values)) {
    return values ?? "";
  }
  return values.join(", ");
}

function parseCsvValues(raw) {
  return String(raw || "")
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean)
    .map((item) => {
      if (item.toLowerCase() === "true") return true;
      if (item.toLowerCase() === "false") return false;
      const value = Number(item);
      return Number.isFinite(value) ? value : item;
    });
}

const MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function formatDateLabel(dateValue) {
  if (!dateValue) return null;
  const parsed = new Date(`${dateValue}T00:00:00Z`);
  if (Number.isNaN(parsed.getTime())) return null;
  return `${String(parsed.getUTCDate()).padStart(2, "0")} ${MONTH_LABELS[parsed.getUTCMonth()]} ${parsed.getUTCFullYear()}`;
}

function formatMonthGroup(dateValue) {
  if (!dateValue) return null;
  const parsed = new Date(`${dateValue}T00:00:00Z`);
  if (Number.isNaN(parsed.getTime())) return null;
  return `${MONTH_LABELS[parsed.getUTCMonth()]} ${parsed.getUTCFullYear()}`;
}

function buildTestDayOptions(options) {
  const rawDays = Array.isArray(options?.test_days) ? options.test_days : [];
  const count = Math.max(Number(options?.test_day_count) || 0, rawDays.length);
  return Array.from({ length: count }, (_, idx) => {
    const day = rawDays[idx] || {};
    const dateLabel = formatDateLabel(day.date);
    return {
      index: Number.isFinite(Number(day.index)) ? Number(day.index) : idx,
      label: day.label || dateLabel || `Day ${idx + 1}`,
      groupLabel: day.month_label || formatMonthGroup(day.date) || "Test period",
      path: day.path || "",
    };
  });
}

function groupTestDays(testDays) {
  const groups = [];
  const byLabel = new Map();
  for (const day of testDays) {
    const label = day.groupLabel || "Test period";
    if (!byLabel.has(label)) {
      const group = { label, days: [] };
      byLabel.set(label, group);
      groups.push(group);
    }
    byLabel.get(label).days.push(day);
  }
  return groups;
}

function BacktestPage() {
  const [options, setOptions] = useState(null);
  const [optionsError, setOptionsError] = useState(null);
  const [selectedStrategies, setSelectedStrategies] = useState([]);
  const [expandedStrategies, setExpandedStrategies] = useState({});
  const [gridText, setGridText] = useState({});
  const [selectedDays, setSelectedDays] = useState([]);
  const [baselineMode, setBaselineMode] = useState("sequential_full_test");
  const [numRuns, setNumRuns] = useState(200);
  const [isSetupOpen, setIsSetupOpen] = useState(true);
  const [includeTrainedModel, setIncludeTrainedModel] = useState(false);
  const [checkpointPath, setCheckpointPath] = useState("checkpoints/checkpoint_best.pth");
  const [job, setJob] = useState(null);
  const [submitError, setSubmitError] = useState(null);
  const [completionToast, setCompletionToast] = useState(null);
  const [previewIndex, setPreviewIndex] = useState(null);
  const previousJobStatusRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    async function loadOptions() {
      try {
        const response = await fetch("/api/backtest/options");
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        const payload = await response.json();
        if (cancelled) return;
        setOptions(payload);
        setOptionsError(payload.ok ? null : payload.error || "Backtest options unavailable");
        const strategies = Array.isArray(payload.strategies) ? payload.strategies : [];
        setSelectedStrategies(strategies.map((item) => item.id));
        setBaselineMode(payload.default_baseline_mode || "sequential_full_test");
        setNumRuns(payload.default_num_runs || 200);
        setCheckpointPath(payload.default_checkpoint_path || "checkpoints/checkpoint_best.pth");
        setSelectedDays(buildTestDayOptions(payload).map((day) => day.index));
        const nextGrid = {};
        for (const strategy of strategies) {
          nextGrid[strategy.id] = {};
          for (const [key, value] of Object.entries(strategy.params || {})) {
            nextGrid[strategy.id][key] = valuesToCsv(value);
          }
        }
        setGridText(nextGrid);
      } catch (err) {
        if (!cancelled) {
          setOptionsError(String(err));
        }
      }
    }
    loadOptions();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    async function restoreLatestJob() {
      try {
        const response = await fetch("/api/backtest/jobs");
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        const payload = await response.json();
        const jobs = Array.isArray(payload.jobs) ? payload.jobs : [];
        const latestJob = jobs.find((item) => item.status === "running") || jobs[0];
        if (!cancelled && latestJob) {
          setJob((currentJob) => currentJob || latestJob);
        }
      } catch (err) {
        if (!cancelled) {
          setSubmitError(String(err));
        }
      }
    }
    restoreLatestJob();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!job?.id || job.status !== "running") {
      return undefined;
    }
    let cancelled = false;
    async function refreshJob() {
      try {
        const response = await fetch(`/api/backtest/jobs/${job.id}`);
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        const payload = await response.json();
        if (!cancelled) {
          setJob(payload);
        }
      } catch (err) {
        if (!cancelled) {
          setSubmitError(String(err));
        }
      }
    }
    refreshJob();
    const timerId = window.setInterval(refreshJob, 1200);
    return () => {
      cancelled = true;
      window.clearInterval(timerId);
    };
  }, [job?.id, job?.status]);

  useEffect(() => {
    const previous = previousJobStatusRef.current;
    if (job?.id && job.status === "completed" && previous?.id === job.id && previous.status === "running") {
      const elapsed = Number(job.updated_at) - Number(job.created_at);
      const elapsedLabel = Number.isFinite(elapsed) && elapsed > 0 ? ` in ${formatDuration(elapsed)}` : "";
      const artifactCount = Array.isArray(job.result?.artifacts) ? job.result.artifacts.length : 0;
      setCompletionToast({
        id: `${job.id}:${job.updated_at || Date.now()}`,
        title: "Backtest completed",
        detail: `Results are ready${elapsedLabel}${artifactCount > 0 ? `, ${artifactCount} artifacts saved` : ""}.`,
      });
    }
    previousJobStatusRef.current = job?.id ? { id: job.id, status: job.status } : null;
  }, [job]);

  useEffect(() => {
    if (!completionToast) {
      return undefined;
    }
    const timerId = window.setTimeout(() => setCompletionToast(null), 7000);
    return () => window.clearTimeout(timerId);
  }, [completionToast]);

  const strategies = options?.strategies || [];
  const testDays = useMemo(() => buildTestDayOptions(options), [options]);
  const testDayGroups = useMemo(() => groupTestDays(testDays), [testDays]);
  const testDayCount = testDays.length;
  const canRun = (selectedStrategies.length > 0 || includeTrainedModel) && job?.status !== "running";
  const stats = job?.result?.stats || [];
  const imageArtifacts = (job?.result?.artifacts || []).filter((item) => /\.(jpe?g|png)$/i.test(item.name));
  const dataArtifacts = (job?.result?.artifacts || []).filter((item) => !/\.(jpe?g|png)$/i.test(item.name));
  const previewArtifact = previewIndex !== null ? imageArtifacts[previewIndex] : null;
  const progress = job?.progress || null;
  const progressPercent = Math.max(
    0,
    Math.min(100, Number(progress?.percent ?? (job?.status === "completed" ? 100 : 0)) || 0)
  );
  const progressCurrent = Number(progress?.current);
  const progressTotal = Number(progress?.total);
  const progressDetail =
    Number.isFinite(progressCurrent) && Number.isFinite(progressTotal) && progressTotal > 0
      ? `${Math.min(progressCurrent, progressTotal)}/${progressTotal}`
      : null;
  const progressEta = estimateBacktestEta(job);
  const progressMessage = progress?.message || (job?.status === "running" ? "Running backtest" : "Backtest ready");
  const visibleError = submitError || optionsError;

  useEffect(() => {
    if (previewIndex !== null && previewIndex >= imageArtifacts.length) {
      setPreviewIndex(null);
    }
  }, [imageArtifacts.length, previewIndex]);

  useEffect(() => {
    if (previewIndex === null || imageArtifacts.length === 0) {
      return undefined;
    }

    const handleKeyDown = (event) => {
      if (event.key === "Escape") {
        setPreviewIndex(null);
      } else if (event.key === "ArrowLeft") {
        setPreviewIndex((index) => (index === null ? index : (index - 1 + imageArtifacts.length) % imageArtifacts.length));
      } else if (event.key === "ArrowRight") {
        setPreviewIndex((index) => (index === null ? index : (index + 1) % imageArtifacts.length));
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [imageArtifacts.length, previewIndex]);

  const openArtifactPreview = (index) => {
    setPreviewIndex(index);
  };

  const showPreviousArtifact = () => {
    setPreviewIndex((index) => (index === null ? index : (index - 1 + imageArtifacts.length) % imageArtifacts.length));
  };

  const showNextArtifact = () => {
    setPreviewIndex((index) => (index === null ? index : (index + 1) % imageArtifacts.length));
  };

  const toggleStrategy = (strategyId) => {
    setSelectedStrategies((prev) =>
      prev.includes(strategyId)
        ? prev.filter((id) => id !== strategyId)
        : [...prev, strategyId]
    );
  };

  const toggleStrategyParams = (strategyId) => {
    setExpandedStrategies((prev) => ({
      ...prev,
      [strategyId]: !prev[strategyId],
    }));
  };

  const toggleDay = (dayIdx) => {
    setSelectedDays((prev) =>
      prev.includes(dayIdx)
        ? prev.filter((idx) => idx !== dayIdx)
        : [...prev, dayIdx].sort((a, b) => a - b)
    );
  };

  const setDayGroupSelection = (days, shouldSelect) => {
    const indices = days.map((day) => day.index);
    setSelectedDays((prev) => {
      const next = new Set(prev);
      for (const idx of indices) {
        if (shouldSelect) next.add(idx);
        else next.delete(idx);
      }
      return Array.from(next).sort((a, b) => a - b);
    });
  };

  const updateGridValue = (strategyId, paramName, value) => {
    setGridText((prev) => ({
      ...prev,
      [strategyId]: {
        ...(prev[strategyId] || {}),
        [paramName]: value,
      },
    }));
  };

  const startBacktest = async () => {
    setSubmitError(null);
    const grid = {};
    for (const strategyId of selectedStrategies) {
      grid[strategyId] = {};
      for (const [paramName, raw] of Object.entries(gridText[strategyId] || {})) {
        grid[strategyId][paramName] = parseCsvValues(raw);
      }
    }

    try {
      const response = await fetch("/api/backtest/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          strategies: selectedStrategies,
          grid,
          selected_test_day_indices: selectedDays,
          baseline_mode: baselineMode,
          num_runs: Number(numRuns),
          image_format: "jpg",
          include_trained_model: includeTrainedModel,
          checkpoint_path: checkpointPath,
        }),
      });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        throw new Error(payload.error || `HTTP ${response.status}`);
      }
      setJob(payload);
    } catch (err) {
      setSubmitError(String(err));
    }
  };

  return (
    <div className={`backtest-page${isSetupOpen ? "" : " setup-closed"}`}>
      <BacktestCompletionToast toast={completionToast} onDismiss={() => setCompletionToast(null)} />
      <section className="backtest-control-panel">
        <div className="panel-title static-title setup-title">
          <span>Backtest Setup</span>
          <button type="button" onClick={() => setIsSetupOpen(false)}>Close</button>
        </div>
        <BacktestErrorAlert error={visibleError} />

        <div className="form-row">
          <label htmlFor="baseline-mode">Mode</label>
          <select id="baseline-mode" value={baselineMode} onChange={(event) => setBaselineMode(event.target.value)}>
            <option value="random">Random episodes</option>
            <option value="sequential_full_test">Sequential full test</option>
          </select>
        </div>

        <div className="form-row">
          <label htmlFor="baseline-runs">Episodes per strategy</label>
          <input
            id="baseline-runs"
            type="number"
            min="1"
            value={numRuns}
            disabled={baselineMode !== "random"}
            onChange={(event) => setNumRuns(event.target.value)}
          />
        </div>

        <div className="form-block">
          <div className="form-block-title">Test days</div>
          <div className="day-group-list">
            {testDayGroups.map((group) => {
              const selectedInGroup = group.days.filter((day) => selectedDays.includes(day.index)).length;
              const allSelected = selectedInGroup === group.days.length;
              return (
                <div key={group.label} className="day-group">
                  <div className="day-group-header">
                    <span>{group.label}</span>
                    <button
                      type="button"
                      onClick={() => setDayGroupSelection(group.days, !allSelected)}
                    >
                      {allSelected ? "Clear" : "Select all"}
                    </button>
                  </div>
                  <div className="day-grid">
                    {group.days.map((day) => (
                      <label key={day.index} className="check-pill date-pill" title={day.path}>
                        <input
                          type="checkbox"
                          checked={selectedDays.includes(day.index)}
                          onChange={() => toggleDay(day.index)}
                        />
                        {day.label}
                      </label>
                    ))}
                  </div>
                </div>
              );
            })}
            {testDayCount === 0 && <span className="muted-text">No test days detected from config.</span>}
          </div>
        </div>

        <div className="form-block">
          <div className="form-block-title">Strategies and parameter grids</div>
          <div className="strategy-grid">
            {strategies.map((strategy) => {
              const paramNames = Object.keys(strategy.params || {});
              const isExpanded = Boolean(expandedStrategies[strategy.id]);
              const isSelected = selectedStrategies.includes(strategy.id);
              return (
                <div
                  key={strategy.id}
                  className={`strategy-card${isSelected ? " enabled" : ""}${isExpanded ? " expanded" : ""}`}
                >
                  <div className="strategy-card-header">
                    <label className="strategy-toggle">
                      <input
                        type="checkbox"
                        checked={isSelected}
                        onChange={() => toggleStrategy(strategy.id)}
                      />
                      <span>{strategy.label}</span>
                    </label>
                    <div className="strategy-card-actions">
                      <span>{paramNames.length} params</span>
                      <button
                        type="button"
                        aria-expanded={isExpanded}
                        onClick={() => toggleStrategyParams(strategy.id)}
                      >
                        {isExpanded ? "Hide" : "Show"}
                      </button>
                    </div>
                  </div>
                  {isExpanded && (
                    <div className="param-grid">
                      {paramNames.map((paramName) => (
                        <label key={paramName}>
                          <span>{paramName}</span>
                          <input
                            value={gridText[strategy.id]?.[paramName] ?? ""}
                            onChange={(event) => updateGridValue(strategy.id, paramName, event.target.value)}
                            placeholder="comma separated"
                          />
                        </label>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div className="form-block">
          <div className="form-block-title">Trained model</div>
          <div className={`trained-model-card${includeTrainedModel ? " enabled" : ""}`}>
            <label className="trained-model-toggle">
              <span>
                <input
                  type="checkbox"
                  checked={includeTrainedModel}
                  onChange={(event) => setIncludeTrainedModel(event.target.checked)}
                />
                Run best checkpoint with baselines
              </span>
            </label>
            <div className="trained-model-path">
              <label>
                <span>checkpoint_path</span>
                <input
                  value={checkpointPath}
                  disabled={!includeTrainedModel}
                  onChange={(event) => setCheckpointPath(event.target.value)}
                  placeholder="checkpoints/checkpoint_best.pth"
                />
              </label>
            </div>
            {options?.default_checkpoint_exists === false && (
              <p className="form-note">
                Default best checkpoint was not found yet. Train a model or provide another path.
              </p>
            )}
          </div>
        </div>

        <button className="primary-action" type="button" disabled={!canRun} onClick={startBacktest}>
          {job?.status === "running" ? "Backtest running..." : "Run Backtest"}
        </button>
      </section>

      <section className="backtest-results">
        <div className="results-header">
          <div>
            <h2>Results</h2>
            <p>JPG plots and statistics are saved on the backend after every run.</p>
          </div>
          <div className="results-actions">
            <button type="button" className="drawer-toggle" onClick={() => setIsSetupOpen((open) => !open)}>
              {isSetupOpen ? "Hide setup" : "Show setup"}
            </button>
            {job && <span className={`status-pill ${job.status === "completed" ? "ok" : job.status === "failed" ? "bad" : ""}`}>{job.status}</span>}
          </div>
        </div>

        {job?.status === "failed" && (
          <div className="banner warning">
            {job.error?.message || "Backtest failed"}
          </div>
        )}

        {job && (
          <div className="backtest-progress-card">
            <div className="backtest-progress-meta">
              <div>
                <strong>{progressMessage}</strong>
                <span>
                  {progressDetail ? `${progressDetail} work units` : "Preparing progress details"}
                  {progressEta ? ` - ETA ${progressEta}` : ""}
                </span>
              </div>
              <b>{formatNumber(progressPercent, 1)}%</b>
            </div>
            <div className="backtest-progress-track" aria-label="Backtest progress">
              <div className="backtest-progress-fill" style={{ width: `${progressPercent}%` }} />
            </div>
          </div>
        )}

        {stats.length > 0 && (
          <>
            <div className="stats-grid backtest-stats">
              <Metric label="Strategies" value={job.result?.num_strategies ?? stats.length} />
              <Metric label="Test Days" value={job.result?.num_test_days ?? "n/a"} />
              <Metric label="Best Mean PnL" value={formatNumber(Math.max(...stats.map((row) => row.Mean)))} />
              <Metric label="Mode" value={job.result?.baseline_mode ?? baselineMode} />
            </div>

            <div className="panel backtest-chart-panel">
              <div className="panel-title static-title">Mean PnL by Strategy</div>
              <ChartWrapper>
                <BarChart data={stats} margin={{ top: 12, right: 18, bottom: 12, left: 8 }} barCategoryGap="40%">
                  <CartesianGrid stroke={CHART_GRID_COLOR} />
                  <XAxis dataKey="Strategy" tick={<StrategyAxisTick />} interval={0} height={58} tickLine={false} />
                  <YAxis axisLine={{ stroke: CHART_AXIS_COLOR }} tickLine={false} tick={AXIS_TICK_STYLE} />
                  <Tooltip
                    formatter={(value) => formatNumber(value)}
                    cursor={false}
                    contentStyle={TOOLTIP_CONTENT_STYLE}
                    labelStyle={TOOLTIP_LABEL_STYLE}
                    itemStyle={TOOLTIP_ITEM_STYLE}
                  />
                  <ReferenceLine y={0} stroke={CHART_AXIS_COLOR} />
                  <Bar dataKey="Mean" name="Mean PnL" barSize={28} maxBarSize={34} isAnimationActive={false}>
                    {stats.map((row) => (
                      <Cell key={row.Strategy} fill={row.Mean >= 0 ? CHART_COLORS.buy : CHART_COLORS.sell} />
                    ))}
                  </Bar>
                </BarChart>
              </ChartWrapper>
            </div>

            <div className="stats-table-wrap">
              <table className="stats-table">
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th>Mean</th>
                    <th>Std</th>
                    <th>Min</th>
                    <th>Max</th>
                    <th>Median</th>
                    <th>N</th>
                  </tr>
                </thead>
                <tbody>
                  {stats.map((row) => (
                    <tr key={row.Strategy}>
                      <td>{row.Strategy}</td>
                      <td>{formatNumber(row.Mean)}</td>
                      <td>{formatNumber(row.Std)}</td>
                      <td>{formatNumber(row.Min)}</td>
                      <td>{formatNumber(row.Max)}</td>
                      <td>{formatNumber(row.Median)}</td>
                      <td>{row.N}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}

        {imageArtifacts.length > 0 && (
          <div className="artifact-grid">
            {imageArtifacts.map((artifact, index) => (
              <button
                key={artifact.name}
                type="button"
                className="artifact-card"
                onClick={() => openArtifactPreview(index)}
                aria-label={`Preview ${artifact.name}`}
              >
                <img src={artifact.url} alt={artifact.name} />
                <span>{artifact.name}</span>
              </button>
            ))}
          </div>
        )}

        {previewArtifact && (
          <div className="artifact-preview-backdrop" role="dialog" aria-modal="true" aria-label="Plot preview">
            <button
              type="button"
              className="artifact-preview-scrim"
              aria-label="Close preview"
              onClick={() => setPreviewIndex(null)}
            />
            <div className="artifact-preview-modal">
              <div className="artifact-preview-header">
                <div>
                  <strong>{previewArtifact.name}</strong>
                  <span>
                    {previewIndex + 1} / {imageArtifacts.length}
                  </span>
                </div>
                <div className="artifact-preview-actions">
                  <a href={previewArtifact.url} download>
                    Download
                  </a>
                  <button type="button" onClick={() => setPreviewIndex(null)} aria-label="Close preview">
                    Close
                  </button>
                </div>
              </div>
              <div className="artifact-preview-body">
                {imageArtifacts.length > 1 && (
                  <button
                    type="button"
                    className="artifact-preview-nav previous"
                    onClick={showPreviousArtifact}
                    aria-label="Previous plot"
                  />
                )}
                <img src={previewArtifact.url} alt={previewArtifact.name} />
                {imageArtifacts.length > 1 && (
                  <button
                    type="button"
                    className="artifact-preview-nav next"
                    onClick={showNextArtifact}
                    aria-label="Next plot"
                  />
                )}
              </div>
            </div>
          </div>
        )}

        {dataArtifacts.length > 0 && (
          <div className="download-row">
            {dataArtifacts.map((artifact) => (
              <a key={artifact.name} href={artifact.url} download>
                {artifact.name}
              </a>
            ))}
          </div>
        )}

        {!job && (
          <div className="empty-state">
            Choose a strategy grid and test days, then run a backtest to generate plots and statistics.
          </div>
        )}
      </section>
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

function formatGapDuration(seconds) {
  const s = Math.max(0, Math.round(Number(seconds) || 0));
  if (s < 60) return `${s}s`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m}m`;
  const h = Math.floor(m / 60);
  const rm = m - h * 60;
  if (rm === 0) return `${h}h`;
  return `${h}h ${rm}m`;
}

function ExchangeMidPriceChart({ series, themeId }) {
  const rootRef = useRef(null);
  const chartRef = useRef(null);
  const lineSeriesRef = useRef(null);
  const markersRef = useRef([]);
  const gapsRef = useRef([]);
  const overlayRafRef = useRef(null);
  const overlayRebuildRef = useRef(() => {});
  const hasFittedContentRef = useRef(false);
  const [overlayTriangles, setOverlayTriangles] = useState([]);
  const [overlayGaps, setOverlayGaps] = useState([]);

  useEffect(() => {
    if (!rootRef.current) {
      return;
    }

    const theme = getLightweightChartTheme(rootRef.current);
    const chart = createChart(rootRef.current, {
      layout: {
        background: { color: theme.background },
        textColor: theme.text,
      },
      grid: {
        vertLines: { color: theme.grid },
        horzLines: { color: theme.grid },
      },
      rightPriceScale: {
        borderColor: theme.axis,
      },
      localization: {
        timeFormatter: (epochSeconds) => {
          const d = new Date(epochSeconds * 1000);
          return d.toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
            hour12: false,
          });
        },
      },
      timeScale: {
        borderColor: theme.axis,
        rightOffset: 4,
        timeVisible: true,
        secondsVisible: true,
        tickMarkFormatter: (epochSeconds, tickMarkType) => {
          const d = new Date(epochSeconds * 1000);
          // TickMarkType: 0=Year, 1=Month, 2=DayOfMonth, 3=Time, 4=TimeWithSeconds
          if (tickMarkType <= 2) {
            return d.toLocaleDateString([], { month: "short", day: "numeric" });
          }
          return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
        },
      },
      crosshair: {
        mode: 0,
      },
    });

    const lineSeries = chart.addLineSeries({
      color: theme.line,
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
      const plotHeight = rootRef.current.clientHeight || 0;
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

      const nextGaps = [];
      for (const gap of gapsRef.current) {
        const xPrev = ts.timeToCoordinate(Number(gap.prevTime));
        const xNext = ts.timeToCoordinate(Number(gap.nextTime));
        if (!Number.isFinite(xPrev) || !Number.isFinite(xNext)) continue;
        const xMid = (xPrev + xNext) / 2;
        if (xMid < 0 || xMid > plotWidth) continue;
        const widthPx = Math.max(2, xNext - xPrev);
        nextGaps.push({
          xPrev,
          xNext,
          xMid,
          widthPx,
          label: formatGapDuration(gap.gapSec),
          plotHeight,
        });
      }
      setOverlayGaps(nextGaps);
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
      setOverlayGaps([]);
    };
  }, [themeId]);

  useEffect(() => {
    if (!lineSeriesRef.current || !chartRef.current) {
      return;
    }

    // build the line strictly against unique market timestamps
    const lineByTime = new Map();
    const seenTrades = new Set();
    const nextMarkers = [];
    for (const row of series) {
      const market = Number(row.marketTimeSec);
      const fallback = Number(row.timeSec);
      const time =
        Number.isFinite(market) && market > 0
          ? market
          : Number.isFinite(fallback)
            ? fallback
            : null;
      const mid = Number(row.mid_price);
      if (time !== null && Number.isFinite(mid) && !lineByTime.has(time)) {
        lineByTime.set(time, {
          value: mid,
          episodeId:
            row.episode_id === null || row.episode_id === undefined
              ? null
              : String(row.episode_id),
        });
      }
      for (const trade of row.executed_trades || []) {
        const price = Number(trade.price);
        const volume = Number(trade.volume);
        if (time === null || !Number.isFinite(price)) {
          continue;
        }
        const side = String(trade.side || "").toLowerCase();
        if (side !== "buy" && side !== "sell") {
          continue;
        }
        const dedupeKey = `${time}:${side}:${price}:${Number.isFinite(volume) ? volume : "?"}`;
        if (seenTrades.has(dedupeKey)) {
          continue;
        }
        seenTrades.add(dedupeKey);
        nextMarkers.push({
          time,
          price,
          side,
          color: side === "buy" ? CHART_COLORS.buyStrong : CHART_COLORS.sellStrong,
        });
      }
    }

    const sortedTimes = Array.from(lineByTime.keys()).sort((a, b) => a - b);
    const lineData = [];
    const nextGaps = [];
    let prev = null;
    for (const time of sortedTimes) {
      const entry = lineByTime.get(time);
      if (prev !== null) {
        const epChanged =
          prev.episodeId !== null &&
          entry.episodeId !== null &&
          prev.episodeId !== entry.episodeId;
        if (epChanged) {
          const gap = time - prev.time;
          const breakTime = prev.time + Math.max(gap / 2, 1e-6);
          if (breakTime < time) {
            lineData.push({ time: breakTime });
          }
          if (gap > 1) {
            nextGaps.push({
              prevTime: prev.time,
              nextTime: time,
              gapSec: gap,
            });
          }
        }
      }
      lineData.push({ time, value: entry.value });
      prev = { time, episodeId: entry.episodeId };
    }

    markersRef.current = nextMarkers;
    gapsRef.current = nextGaps;
    lineSeriesRef.current.setData(lineData);
    if (lineData.length > 0) {
      if (!hasFittedContentRef.current) {
        chartRef.current.timeScale().fitContent();
        hasFittedContentRef.current = true;
      } else {
        // keep the view anchored to the latest data so the Y-axis auto-scales
        // to the currently visible price range.
        chartRef.current.timeScale().scrollToPosition(5, false);
      }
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
        {overlayGaps.map((g, idx) => {
          const top = 6;
          const bottom = Math.max(top + 14, (g.plotHeight || 200) - 28);
          const labelMinWidth = 70;
          const showLabel = g.widthPx >= labelMinWidth;
          return (
            <g key={`gap-${idx}-${g.xMid}`}>
              <rect
                x={g.xPrev}
                y={top}
                width={Math.max(1, g.xNext - g.xPrev)}
                height={Math.max(0, bottom - top)}
                fill="rgba(255, 168, 38, 0.06)"
              />
              <line
                x1={g.xPrev}
                x2={g.xPrev}
                y1={top}
                y2={bottom}
                stroke="rgba(255, 168, 38, 0.55)"
                strokeWidth={1}
                strokeDasharray="3 3"
              />
              <line
                x1={g.xNext}
                x2={g.xNext}
                y1={top}
                y2={bottom}
                stroke="rgba(255, 168, 38, 0.55)"
                strokeWidth={1}
                strokeDasharray="3 3"
              />
              {showLabel && (
                <g>
                  <rect
                    x={g.xMid - 32}
                    y={top + 2}
                    width={64}
                    height={18}
                    rx={4}
                    fill="rgba(20, 20, 24, 0.85)"
                    stroke="rgba(255, 168, 38, 0.6)"
                    strokeWidth={1}
                  />
                  <text
                    x={g.xMid}
                    y={top + 14}
                    textAnchor="middle"
                    fill="rgba(255, 200, 120, 0.95)"
                    fontSize={11}
                    fontFamily="ui-monospace, SFMono-Regular, monospace"
                  >
                    Δt {g.label}
                  </text>
                </g>
              )}
            </g>
          );
        })}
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

const ExchangeCandlesChart = forwardRef(function ExchangeCandlesChart({ candles, markers, themeId, intervalSec = 1 }, ref) {
  useImperativeHandle(ref, () => ({
    fit() {
      if (chartRef.current) {
        chartRef.current.timeScale().fitContent();
      }
    },
  }));
  const rootRef = useRef(null);
  const chartRef = useRef(null);
  const candleSeriesRef = useRef(null);
  const markersRef = useRef([]);
  const overlayRafRef = useRef(null);
  const overlayRebuildRef = useRef(() => {});
  const hasFittedContentRef = useRef(false);
  const [executionPoints, setExecutionPoints] = useState([]);

  useEffect(() => {
    if (!rootRef.current) {
      return;
    }

    const theme = getLightweightChartTheme(rootRef.current);
    const chart = createChart(rootRef.current, {
      layout: {
        background: { color: theme.background },
        textColor: theme.text,
      },
      grid: {
        vertLines: { color: theme.grid },
        horzLines: { color: theme.grid },
      },
      rightPriceScale: {
        borderColor: theme.axis,
      },
      localization: {
        timeFormatter: (epochSeconds) => {
          const d = new Date(epochSeconds * 1000);
          return d.toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
            hour12: false,
          });
        },
      },
      timeScale: {
        borderColor: theme.axis,
        rightOffset: 4,
        timeVisible: true,
        secondsVisible: true,
        tickMarkFormatter: (epochSeconds, tickMarkType) => {
          const d = new Date(epochSeconds * 1000);
          if (tickMarkType <= 2) {
            return d.toLocaleDateString([], { month: "short", day: "numeric" });
          }
          return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
        },
      },
      crosshair: {
        mode: 0,
      },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: "rgba(74, 222, 128, 0.38)",
      downColor: "rgba(248, 113, 113, 0.38)",
      borderUpColor: CHART_COLORS.buyStrong,
      borderDownColor: CHART_COLORS.sellStrong,
      wickUpColor: CHART_COLORS.buyStrong,
      wickDownColor: CHART_COLORS.sellStrong,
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
      const visibleRange = ts.getVisibleRange?.();
      const rightScaleWidth = chartRef.current.priceScale("right").width() || 0;
      const plotWidth = Math.max(0, rootRef.current.clientWidth - rightScaleWidth);
      const safeInterval = Math.max(1, Number(intervalSec) || 1);
      const visibleMarkers = markersRef.current.filter((marker) => {
        if (!visibleRange) return true;
        return marker.time >= Number(visibleRange.from) - safeInterval && marker.time <= Number(visibleRange.to) + safeInterval;
      });
      const stride = Math.max(1, Math.ceil(visibleMarkers.length / MAX_CANDLE_EXECUTION_MARKERS));
      const showLabels = visibleMarkers.length <= MAX_CANDLE_EXECUTION_LABELS;
      const next = [];

      for (let index = 0; index < visibleMarkers.length; index += stride) {
        const marker = visibleMarkers[index];
        const candleTime = Number.isFinite(marker.candleTime) ? marker.candleTime : marker.time;
        const baseX = ts.timeToCoordinate(candleTime);
        const y = candleSeriesRef.current.priceToCoordinate(marker.price);
        if (!Number.isFinite(baseX) || !Number.isFinite(y)) {
          continue;
        }

        const nextX = ts.timeToCoordinate(candleTime + safeInterval);
        const prevX = ts.timeToCoordinate(candleTime - safeInterval);
        const stepWidth =
          Number.isFinite(nextX) && Number.isFinite(baseX)
            ? Math.abs(nextX - baseX)
            : Number.isFinite(prevX) && Number.isFinite(baseX)
              ? Math.abs(baseX - prevX)
              : 0;
        const offsetRatio = Math.max(0, Math.min(1, (marker.time - candleTime) / safeInterval));
        const x = stepWidth > 0 ? baseX - stepWidth / 2 + offsetRatio * stepWidth : baseX;

        if (!Number.isFinite(x) || x < 0 || x > plotWidth || y < -16 || y > rootRef.current.clientHeight + 16) {
          continue;
        }

        next.push({
          x,
          y,
          side: marker.side,
          color: marker.color,
          showLabel: showLabels,
        });
      }

      setExecutionPoints(next);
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
      markersRef.current = [];
      hasFittedContentRef.current = false;
      setExecutionPoints([]);
    };
  }, [themeId, intervalSec]);

  useEffect(() => {
    if (!candleSeriesRef.current || !chartRef.current) {
      return;
    }
    const candleData = candles.map((item) => ({
      time: Number(item.time),
      open: Number(item.open),
      high: Number(item.high),
      low: Number(item.low),
      close: Number(item.close),
    }));
    candleSeriesRef.current.setData(candleData);
    if (candleData.length > 0) {
      if (!hasFittedContentRef.current) {
        chartRef.current.timeScale().fitContent();
        hasFittedContentRef.current = true;
      } else {
        chartRef.current.timeScale().scrollToPosition(5, false);
      }
    }
    const seenMarkers = new Set();
    markersRef.current = (markers || [])
      .map((marker) => ({
        time: Number(marker.time),
        candleTime: Number(marker.candleTime ?? marker.time),
        price: Number(marker.price),
        side: String(marker.side || "").toLowerCase(),
        color: marker.color,
      }))
      .filter((marker) => Number.isFinite(marker.time) && Number.isFinite(marker.candleTime) && Number.isFinite(marker.price))
      .sort((a, b) => Number(a.time) - Number(b.time))
      .filter((marker) => {
        if (marker.side !== "buy" && marker.side !== "sell") return false;
        const key = `${marker.time}:${marker.side}:${marker.price}`;
        if (seenMarkers.has(key)) return false;
        seenMarkers.add(key);
        return true;
      });
    candleSeriesRef.current.setMarkers([]);
    if (overlayRafRef.current !== null) {
      cancelAnimationFrame(overlayRafRef.current);
    }
    overlayRafRef.current = requestAnimationFrame(() => {
      overlayRebuildRef.current();
    });
  }, [candles, markers, themeId, intervalSec]);

  return (
    <div className="tv-like-candles-wrapper dark-candles">
      <div className="tv-like-candles" ref={rootRef} />
      <svg className="tv-like-overlay" preserveAspectRatio="none">
        <defs>
          <filter id="candleExecutionGlow">
            <feGaussianBlur stdDeviation="1.2" result="coloredBlur" />
            <feMerge>
              <feMergeNode in="coloredBlur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>
        {executionPoints.map((point, idx) => {
          const isBuy = point.side === "buy";
          const labelY = point.y + (isBuy ? 17 : -10);
          const tickY = point.y;
          return (
            <g key={`${idx}-${point.x}-${point.y}`} filter="url(#candleExecutionGlow)">
              <line
                x1={point.x - 5}
                y1={tickY}
                x2={point.x + 5}
                y2={tickY}
                stroke={point.color}
                strokeWidth="2"
                strokeLinecap="round"
              />
              <circle cx={point.x} cy={point.y} r="3.2" fill={point.color} stroke="rgba(255,255,255,0.72)" strokeWidth="1" />
              {point.showLabel && (
                <text
                  x={point.x}
                  y={labelY}
                  fill={point.color}
                  fontSize="11"
                  fontWeight="800"
                  textAnchor="middle"
                  dominantBaseline="middle"
                >
                  {isBuy ? "B" : "S"}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
});

function ChartWrapper({ children, onWheel, onDoubleClick }) {
  return (
    <div className="chart-wrap" onWheel={onWheel} onDoubleClick={onDoubleClick}>
      <ResponsiveContainer width="100%" height="100%">
        {children}
      </ResponsiveContainer>
    </div>
  );
}
