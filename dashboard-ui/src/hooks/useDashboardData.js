import { useEffect, useRef, useState } from "react";

function pollIntervalMs(eventCount, basePollMs) {
  if (eventCount > 200_000) return Math.max(basePollMs, 8000);
  if (eventCount > 50_000) return Math.max(basePollMs, 5000);
  if (eventCount > 10_000) return Math.max(basePollMs, 3000);
  return basePollMs;
}

async function fetchSnapshot(params, attempt = 0, timeoutMs = 15000) {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);
  let response;
  try {
    response = await fetch(`/api/snapshot?${params.toString()}`, { signal: controller.signal });
  } catch (fetchError) {
    window.clearTimeout(timeoutId);
    if (fetchError?.name === "AbortError") {
      throw new Error("Snapshot request timed out");
    }
    throw fetchError;
  }
  window.clearTimeout(timeoutId);
  if (!response.ok) {
    if (response.status >= 500 && attempt < 2) {
      await new Promise((resolve) => window.setTimeout(resolve, 1000 * (attempt + 1)));
      return fetchSnapshot(params, attempt + 1, timeoutMs);
    }
    throw new Error(`HTTP ${response.status}`);
  }
  return response.json();
}

export function useDashboardData(limit = -1, pollMs = 3000) {
  const [chartSeries, setChartSeries] = useState([]);
  const [episodePnL, setEpisodePnL] = useState([]);
  const [executionMarkers, setExecutionMarkers] = useState([]);
  const [validationEvents, setValidationEvents] = useState([]);
  const [ppoEvents, setPpoEvents] = useState([]);
  const [latestEvent, setLatestEvent] = useState(null);
  const [summary, setSummary] = useState(null);
  const [totalEvents, setTotalEvents] = useState(0);
  const [isConnected, setIsConnected] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [syncProgress, setSyncProgress] = useState(0);
  const [error, setError] = useState(null);
  const sinceStreamIdxRef = useRef(-1);
  const failCountRef = useRef(0);
  const totalEventsRef = useRef(0);
  const bootstrapPendingRef = useRef(true);
  const syncPendingRef = useRef(false);

  useEffect(() => {
    let isActive = true;
    let timerId = null;

    sinceStreamIdxRef.current = -1;
    failCountRef.current = 0;
    bootstrapPendingRef.current = true;
    syncPendingRef.current = false;
    setChartSeries([]);
    setEpisodePnL([]);
    setExecutionMarkers([]);
    setValidationEvents([]);
    setPpoEvents([]);
    setLatestEvent(null);
    setSummary(null);
    setTotalEvents(0);
    setIsConnected(false);
    setIsLoading(true);
    setSyncProgress(0);
    setError(null);

    async function tick() {
      const params = new URLSearchParams({ limit: String(limit) });
      if (sinceStreamIdxRef.current >= 0) {
        params.set("since_stream_idx", String(sinceStreamIdxRef.current));
      }

      try {
        const payload = await fetchSnapshot(params, 0, bootstrapPendingRef.current ? 120000 : 15000);
        if (!isActive) return;

        if (payload.loading) {
          syncPendingRef.current = true;
          setSyncProgress(Number(payload.sync_progress ?? 0));
          setIsLoading(true);
          setIsConnected(false);
          setError(payload.error ?? null);
          return;
        }

        bootstrapPendingRef.current = false;
        syncPendingRef.current = false;

        setChartSeries(Array.isArray(payload.chart_series) ? payload.chart_series : []);
        setEpisodePnL(Array.isArray(payload.episode_pnl) ? payload.episode_pnl : []);
        setExecutionMarkers(Array.isArray(payload.execution_markers) ? payload.execution_markers : []);
        setValidationEvents(Array.isArray(payload.validation_events) ? payload.validation_events : []);
        setPpoEvents(Array.isArray(payload.ppo_events) ? payload.ppo_events : []);
        setLatestEvent(payload.latest_event ?? null);
        setSummary(payload.summary ?? null);
        setTotalEvents(Number(payload.total_events ?? 0));
        totalEventsRef.current = Number(payload.total_events ?? 0);
        setIsConnected(true);
        setIsLoading(false);
        setSyncProgress(1);
        setError(payload.error ?? null);
        failCountRef.current = 0;

        const maxIdx = Number(payload.max_stream_idx);
        if (Number.isFinite(maxIdx) && maxIdx >= 0) {
          sinceStreamIdxRef.current = maxIdx;
        }
      } catch (fetchError) {
        if (!isActive) return;
        failCountRef.current += 1;
        if (failCountRef.current >= 3) {
          setIsConnected(false);
          setIsLoading(false);
        }
        setError(String(fetchError));
      } finally {
        if (isActive) {
          const waitMs = syncPendingRef.current
            ? 1000
            : pollIntervalMs(totalEventsRef.current, pollMs);
          timerId = window.setTimeout(tick, waitMs);
        }
      }
    }

    tick();
    return () => {
      isActive = false;
      if (timerId !== null) window.clearTimeout(timerId);
    };
  }, [limit, pollMs]);

  return {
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
  };
}

export function useMarketOHLC(intervalSec, split = "train") {
  const [candles, setCandles] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);

    async function fetchOHLC() {
      try {
        const res = await fetch(`/api/market-ohlc?split=${split}&interval=${intervalSec}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (!cancelled) {
          setCandles(Array.isArray(data.candles) ? data.candles : []);
          setLoading(false);
        }
      } catch (_error) {
        if (!cancelled) {
          setCandles([]);
          setLoading(false);
        }
      }
    }

    fetchOHLC();
    return () => {
      cancelled = true;
    };
  }, [intervalSec, split]);

  return { candles, loading };
}

export function useMarketMidprice(split = "train", maxPoints = 10000) {
  const [rows, setRows] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);

    async function fetchMidprice() {
      try {
        const res = await fetch(`/api/market-midprice?split=${split}&max_points=${maxPoints}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (!cancelled) {
          setRows(Array.isArray(data.rows) ? data.rows : []);
          setLoading(false);
        }
      } catch (_error) {
        if (!cancelled) {
          setRows([]);
          setLoading(false);
        }
      }
    }

    fetchMidprice();
    return () => {
      cancelled = true;
    };
  }, [split, maxPoints]);

  return { rows, loading };
}
