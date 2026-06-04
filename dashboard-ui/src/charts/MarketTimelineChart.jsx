import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createChart } from "lightweight-charts";
import { formatMarketTime } from "../utils/chartData";

const BUY_COLOR = "rgba(74, 222, 128, 0.9)";
const SELL_COLOR = "rgba(248, 113, 113, 0.9)";
const MAX_VISIBLE_EXECUTION_MARKERS = 650;

function readCssVar(element, name, fallback) {
  if (!element || typeof window === "undefined") return fallback;
  const frame = element.closest(".app-frame") || document.documentElement;
  const value = window.getComputedStyle(frame).getPropertyValue(name).trim();
  return value || fallback;
}

function getTheme(element) {
  return {
    background: readCssVar(element, "--chart-bg", "#070b12"),
    text: readCssVar(element, "--muted", "#9aa4b2"),
    grid: readCssVar(element, "--chart-grid", "rgba(120, 140, 170, 0.16)"),
    axis: readCssVar(element, "--chart-axis", "rgba(120, 140, 170, 0.35)"),
    line: readCssVar(element, "--chart-line", "#aeb8c4"),
    marketSpread: readCssVar(element, "--chart-market-spread", "#6ea8d8"),
    quotedSpread: readCssVar(element, "--chart-quoted-spread", "#d6b04c"),
  };
}

function baseOptions(theme) {
  return {
    layout: {
      background: { color: theme.background },
      textColor: theme.text,
      fontSize: 9,
    },
    grid: {
      vertLines: { color: theme.grid },
      horzLines: { color: theme.grid },
    },
    rightPriceScale: {
      borderColor: theme.axis,
    },
    timeScale: {
      borderColor: theme.axis,
      timeVisible: true,
      secondsVisible: true,
      rightOffset: 6,
      tickMarkFormatter: (epochSeconds) => formatAxisTime(epochSeconds),
    },
    localization: {
      timeFormatter: (epochSeconds) => formatMarketTime(epochSeconds),
    },
    crosshair: {
      mode: 0,
    },
  };
}

function formatAxisTime(epochSeconds) {
  const sec = Number(epochSeconds);
  if (!Number.isFinite(sec)) return "";
  const date = new Date(sec * 1000);
  return date.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
    timeZone: "UTC",
  });
}

function toCandleData(candles) {
  return (candles || [])
    .map((item) => ({
      time: Number(item.time),
      open: Number(item.open),
      high: Number(item.high),
      low: Number(item.low),
      close: Number(item.close),
    }))
    .filter(
      (item) =>
        Number.isFinite(item.time) &&
        Number.isFinite(item.open) &&
        Number.isFinite(item.high) &&
        Number.isFinite(item.low) &&
        Number.isFinite(item.close)
    )
    .sort((a, b) => a.time - b.time);
}

function toLineData(rows, key) {
  return (rows || [])
    .map((row) => {
      const value = Number(row[key]);
      return Number.isFinite(row.time) && Number.isFinite(value)
        ? { time: Number(row.time), value }
        : null;
    })
    .filter(Boolean)
    .sort((a, b) => a.time - b.time);
}

function thinMarkers(markers, maxCount = MAX_VISIBLE_EXECUTION_MARKERS) {
  if (markers.length <= maxCount) return markers;
  const stride = Math.ceil(markers.length / maxCount);
  return markers.filter((_, index) => index % stride === 0);
}

function toExecutionMarkers(executions) {
  return (executions || [])
    .map((trade) => {
      const time = Number(trade.time);
      const price = Number(trade.price);
      const side = String(trade.side || "").toLowerCase();
      if (!Number.isFinite(time) || !Number.isFinite(price) || (side !== "buy" && side !== "sell")) {
        return null;
      }
      const isBuy = side === "buy";
      return {
        time,
        price,
        color: isBuy ? BUY_COLOR : SELL_COLOR,
        side,
      };
    })
    .filter(Boolean)
    .sort((a, b) => a.time - b.time || a.price - b.price);
}

export default function MarketTimelineChart({
  candles,
  marketRows,
  rawMidRows,
  executions,
  themeId,
  intervalLabel,
}) {
  const priceRootRef = useRef(null);
  const spreadRootRef = useRef(null);
  const priceChartRef = useRef(null);
  const spreadChartRef = useRef(null);
  const candleSeriesRef = useRef(null);
  const midSeriesRef = useRef(null);
  const marketSpreadSeriesRef = useRef(null);
  const quotedSpreadSeriesRef = useRef(null);
  const executionMarkersRef = useRef([]);
  const overlayRafRef = useRef(null);
  const overlayRebuildRef = useRef(() => {});
  const resizeObserversRef = useRef([]);
  const initializedRef = useRef(false);
  const programmaticRangeRef = useRef(false);
  const [followLive, setFollowLive] = useState(true);
  const [executionOverlay, setExecutionOverlay] = useState([]);

  const candleData = useMemo(() => toCandleData(candles), [candles]);

  // Prefer full raw dataset midprice. The server emits `{time, value: null}`
  // whitespace points across overnight gaps and discrete-auction pauses so the
  // line breaks instead of interpolating straight across multi-hour holes.
  const midLineData = useMemo(() => {
    if (rawMidRows && rawMidRows.length > 0) {
      return rawMidRows
        .map((r) => {
          const t = Number(r.time);
          if (!Number.isFinite(t)) return null;
          const v = r.value;
          if (v === null || v === undefined) return { time: t };
          const num = Number(v);
          return Number.isFinite(num) ? { time: t, value: num } : { time: t };
        })
        .filter(Boolean)
        .sort((a, b) => a.time - b.time);
    }
    return toLineData(marketRows, "mid");
  }, [rawMidRows, marketRows]);

  const marketSpreadData = useMemo(() => toLineData(marketRows, "marketSpread"), [marketRows]);
  const quotedSpreadData = useMemo(() => toLineData(marketRows, "quotedSpread"), [marketRows]);
  const markerData = useMemo(() => toExecutionMarkers(executions), [executions]);

  const scheduleOverlayRebuild = useCallback(() => {
    if (overlayRafRef.current !== null) {
      cancelAnimationFrame(overlayRafRef.current);
    }
    overlayRafRef.current = requestAnimationFrame(() => {
      overlayRafRef.current = null;
      overlayRebuildRef.current();
    });
  }, []);

  const markProgrammatic = useCallback(() => {
    programmaticRangeRef.current = true;
    window.setTimeout(() => {
      programmaticRangeRef.current = false;
    }, 0);
  }, []);

  const applyFollowLive = useCallback(() => {
    if (!priceChartRef.current || !spreadChartRef.current) return;
    markProgrammatic();
    priceChartRef.current.timeScale().scrollToRealTime();
    spreadChartRef.current.timeScale().scrollToRealTime();
  }, [markProgrammatic]);

  const fitContent = useCallback(() => {
    if (!priceChartRef.current || !spreadChartRef.current) return;
    markProgrammatic();
    priceChartRef.current.timeScale().fitContent();
    spreadChartRef.current.timeScale().fitContent();
  }, [markProgrammatic]);

  useEffect(() => {
    if (!priceRootRef.current || !spreadRootRef.current) return undefined;

    const theme = getTheme(priceRootRef.current);
    const priceChart = createChart(priceRootRef.current, baseOptions(theme));
    const spreadChart = createChart(spreadRootRef.current, {
      ...baseOptions(theme),
      height: 180,
    });

    const candleSeries = priceChart.addCandlestickSeries({
      upColor: "rgba(74, 222, 128, 0.38)",
      downColor: "rgba(248, 113, 113, 0.38)",
      borderUpColor: BUY_COLOR,
      borderDownColor: SELL_COLOR,
      wickUpColor: BUY_COLOR,
      wickDownColor: SELL_COLOR,
      priceLineVisible: false,
    });
    const midSeries = priceChart.addLineSeries({
      color: theme.line,
      lineWidth: 2,
      priceLineVisible: true,
      lastValueVisible: true,
    });
    const marketSpreadSeries = spreadChart.addLineSeries({
      color: theme.marketSpread,
      lineWidth: 1.5,
      priceLineVisible: false,
      title: "Market spread",
    });
    const quotedSpreadSeries = spreadChart.addLineSeries({
      color: theme.quotedSpread,
      lineWidth: 1.5,
      priceLineVisible: false,
      title: "Quoted spread",
    });

    priceChartRef.current = priceChart;
    spreadChartRef.current = spreadChart;
    candleSeriesRef.current = candleSeries;
    midSeriesRef.current = midSeries;
    marketSpreadSeriesRef.current = marketSpreadSeries;
    quotedSpreadSeriesRef.current = quotedSpreadSeries;
    initializedRef.current = false;

    const rebuildExecutionOverlay = () => {
      if (!priceChartRef.current || !candleSeriesRef.current || !priceRootRef.current) {
        return;
      }
      const timeScale = priceChartRef.current.timeScale();
      const rightScaleWidth = priceChartRef.current.priceScale("right").width() || 0;
      const plotWidth = Math.max(0, priceRootRef.current.clientWidth - rightScaleWidth);
      const plotHeight = priceRootRef.current.clientHeight;
      const visible = [];

      for (const marker of executionMarkersRef.current) {
        const x = timeScale.timeToCoordinate(Number(marker.time));
        const y = candleSeriesRef.current.priceToCoordinate(Number(marker.price));
        if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
        if (x < 0 || x > plotWidth || y < 0 || y > plotHeight) continue;
        visible.push({
          x,
          y,
          color: marker.color,
          side: marker.side,
        });
      }

      setExecutionOverlay(thinMarkers(visible));
    };
    overlayRebuildRef.current = rebuildExecutionOverlay;

    const onUserRangeChange = () => {
      if (initializedRef.current && !programmaticRangeRef.current) {
        setFollowLive(false);
      }
      scheduleOverlayRebuild();
    };
    priceChart.timeScale().subscribeVisibleLogicalRangeChange(onUserRangeChange);
    spreadChart.timeScale().subscribeVisibleLogicalRangeChange(onUserRangeChange);

    const makeResizeObserver = (chart, element) => {
      const observer = new ResizeObserver((entries) => {
        for (const entry of entries) {
          chart.applyOptions({
            width: Math.max(1, entry.contentRect.width),
            height: Math.max(1, entry.contentRect.height),
          });
          if (chart === priceChart) {
            scheduleOverlayRebuild();
          }
        }
      });
      observer.observe(element);
      return observer;
    };

    resizeObserversRef.current = [
      makeResizeObserver(priceChart, priceRootRef.current),
      makeResizeObserver(spreadChart, spreadRootRef.current),
    ];

    return () => {
      priceChart.timeScale().unsubscribeVisibleLogicalRangeChange(onUserRangeChange);
      spreadChart.timeScale().unsubscribeVisibleLogicalRangeChange(onUserRangeChange);
      for (const observer of resizeObserversRef.current) observer.disconnect();
      resizeObserversRef.current = [];
      if (overlayRafRef.current !== null) {
        cancelAnimationFrame(overlayRafRef.current);
        overlayRafRef.current = null;
      }
      priceChart.remove();
      spreadChart.remove();
      priceChartRef.current = null;
      spreadChartRef.current = null;
      candleSeriesRef.current = null;
      midSeriesRef.current = null;
      marketSpreadSeriesRef.current = null;
      quotedSpreadSeriesRef.current = null;
      initializedRef.current = false;
      setExecutionOverlay([]);
    };
  }, [markProgrammatic, scheduleOverlayRebuild, themeId]);

  useEffect(() => {
    if (
      !candleSeriesRef.current ||
      !midSeriesRef.current ||
      !marketSpreadSeriesRef.current ||
      !quotedSpreadSeriesRef.current
    ) {
      return;
    }

    candleSeriesRef.current.setData(candleData);
    midSeriesRef.current.setData(midLineData);
    executionMarkersRef.current = markerData;
    marketSpreadSeriesRef.current.setData(marketSpreadData);
    quotedSpreadSeriesRef.current.setData(quotedSpreadData);

    if (!initializedRef.current) {
      fitContent();
      initializedRef.current = true;
    } else if (followLive) {
      applyFollowLive();
    }
    scheduleOverlayRebuild();
  }, [
    applyFollowLive,
    candleData,
    fitContent,
    followLive,
    markerData,
    marketSpreadData,
    midLineData,
    quotedSpreadData,
    scheduleOverlayRebuild,
  ]);

  const handleResetView = () => {
    fitContent();
    setFollowLive(false);
  };

  const handleFollowClick = () => {
    setFollowLive(true);
    applyFollowLive();
  };

  return (
    <div className="market-timeline">
      <div className="panel-title market-toolbar">
        <strong>Market timeline</strong>
        <div className="market-toolbar-actions">
          <button type="button" onClick={handleResetView}>Fit</button>
          <button
            type="button"
            className={followLive ? "active" : ""}
            onClick={handleFollowClick}
          >
            Follow live
          </button>
        </div>
      </div>
      <div className="market-price-chart-wrapper">
        <div className="market-price-chart" ref={priceRootRef} />
        <svg className="market-execution-overlay" preserveAspectRatio="none">
          {executionOverlay.map((point, idx) => {
            const isBuy = point.side === "buy";
            const size = 6;
            const trianglePoints = isBuy
              ? `0,0 ${-size},${size * 1.55} ${size},${size * 1.55}`
              : `0,0 ${-size},${-size * 1.55} ${size},${-size * 1.55}`;
            return (
              <g key={`${idx}-${point.x}-${point.y}`} transform={`translate(${point.x} ${point.y})`}>
                <line
                  x1="0"
                  y1={isBuy ? 1 : -1}
                  x2="0"
                  y2={isBuy ? 14 : -14}
                  stroke={point.color}
                  strokeWidth="1.4"
                  strokeLinecap="round"
                  opacity="0.85"
                />
                <polygon points={trianglePoints} fill={point.color} />
                <circle r="2.5" fill="var(--chart-bg)" stroke={point.color} strokeWidth="1.8" />
                <text
                  x="0"
                  y={isBuy ? 25 : -18}
                  fill={point.color}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight="800"
                >
                  {isBuy ? "B" : "S"}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
      <div className="market-subtitle">Market and quoted spread (raw price units)</div>
      <div className="market-spread-chart" ref={spreadRootRef} />
    </div>
  );
}
