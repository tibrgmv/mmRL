export const AXIS_MODES = {
  MARKET_UTC: "marketUtc",
  TRAINING: "training",
};

export function formatMarketTime(unixSeconds) {
  const sec = Number(unixSeconds);
  if (!Number.isFinite(sec)) return "";
  const date = new Date(sec * 1000);
  return date.toLocaleString([], {
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
    timeZone: "UTC",
  });
}

export function filterToActiveRun(events) {
  if (!Array.isArray(events) || events.length === 0) return events;

  const hasRunId = events.some((event) => event.run_id != null);
  if (!hasRunId) return events;

  const latestTsByRunId = new Map();
  for (const event of events) {
    const runId = event.run_id;
    if (runId == null) continue;
    const ts = Number(event.ts ?? 0);
    if (!latestTsByRunId.has(runId) || ts > latestTsByRunId.get(runId)) {
      latestTsByRunId.set(runId, ts);
    }
  }

  let activeRunId = null;
  let maxTs = -Infinity;
  for (const [runId, ts] of latestTsByRunId) {
    if (ts > maxTs) {
      activeRunId = runId;
      maxTs = ts;
    }
  }

  return activeRunId == null ? events : events.filter((event) => event.run_id === activeRunId);
}

export function buildSeries(events) {
  if (!Array.isArray(events) || events.length === 0) return [];

  const singleRun = filterToActiveRun(events);
  const sorted = [...singleRun].sort((a, b) => {
    const aIdx = Number(a.stream_idx);
    const bIdx = Number(b.stream_idx);
    if (Number.isFinite(aIdx) && Number.isFinite(bIdx) && aIdx !== bIdx) {
      return aIdx - bIdx;
    }
    return Number(a.ts ?? 0) - Number(b.ts ?? 0);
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
    if (episodeKey !== null) lastEpisodeKey = episodeKey;

    const streamIdx = Number(event.stream_idx);
    fallbackSeq = Number.isFinite(streamIdx) ? Math.max(fallbackSeq + 1, streamIdx) : fallbackSeq + 1;

    const tsRaw = Number(event.ts);
    fallbackTime = Number.isFinite(tsRaw) && tsRaw > 0
      ? Math.max(fallbackTime + 1, Math.floor(tsRaw))
      : fallbackTime + 1;

    const pnlValue = Number(event.pnl);
    const eventCumulativePnlValue = Number(event.cumulative_pnl);
    if (Number.isFinite(pnlValue)) lastEpisodePnl = pnlValue;

    const cumulativePnl = Number.isFinite(eventCumulativePnlValue)
      ? eventCumulativePnlValue
      : episodeOffsetPnl + (Number.isFinite(pnlValue) ? pnlValue : 0);

    const dataTsRaw = Number(event.data_ts);
    const marketTimeSec = Number.isFinite(dataTsRaw) && dataTsRaw > 0 ? dataTsRaw : null;
    const marketAsk = Number(event.market_ask);
    const marketBid = Number(event.market_bid);
    const agentBid = Number(event.agent_bid);
    const agentAsk = Number(event.agent_ask);

    const marketSpread =
      Number.isFinite(marketAsk) && Number.isFinite(marketBid) ? marketAsk - marketBid : null;
    const quotedSpread =
      Number.isFinite(agentAsk) && Number.isFinite(agentBid) ? agentAsk - agentBid : null;

    const executedTrades = (event.executed_trades || []).map((trade, tradeIdx) => ({
      ...trade,
      data_ts:
        Number.isFinite(Number(trade.data_ts)) && Number(trade.data_ts) > 0
          ? Number(trade.data_ts)
          : marketTimeSec,
      trade_idx: tradeIdx,
    }));

    return {
      ...event,
      axisMode: AXIS_MODES.TRAINING,
      seq: fallbackSeq,
      timeSec: fallbackTime,
      marketTimeSec,
      market_spread: marketSpread,
      quoted_spread: quotedSpread,
      cumulative_pnl: cumulativePnl,
      executed_trades: executedTrades,
      buyExecCount: executedTrades.filter((trade) => String(trade.side).toLowerCase() === "buy").length,
      sellExecCount: executedTrades.filter((trade) => String(trade.side).toLowerCase() === "sell").length,
    };
  });
}

export function lttbDownsample(series, maxPoints, yKey, xKey = null) {
  if (!Array.isArray(series) || series.length <= maxPoints) return series;
  if (maxPoints < 3) return [series[0], series[series.length - 1]];

  const sampled = [series[0]];
  const bucketSize = (series.length - 2) / (maxPoints - 2);
  let lastPicked = 0;

  const getX = (row, idx) => (xKey ? Number(row[xKey]) : idx);
  const getY = (row) => Number(row[yKey]) || 0;

  for (let i = 0; i < maxPoints - 2; i += 1) {
    const nextBucketStart = Math.floor((i + 1) * bucketSize) + 1;
    const nextBucketEnd = Math.min(Math.floor((i + 2) * bucketSize) + 1, series.length);
    const nextBucketLen = Math.max(1, nextBucketEnd - nextBucketStart);
    let avgX = 0;
    let avgY = 0;
    for (let j = nextBucketStart; j < nextBucketEnd; j += 1) {
      avgX += getX(series[j], j);
      avgY += getY(series[j]);
    }
    avgX /= nextBucketLen;
    avgY /= nextBucketLen;

    const curBucketStart = Math.floor(i * bucketSize) + 1;
    const curBucketEnd = nextBucketStart;
    const ax = getX(series[lastPicked], lastPicked);
    const ay = getY(series[lastPicked]);

    let maxArea = -1;
    let maxAreaIdx = curBucketStart;
    for (let j = curBucketStart; j < curBucketEnd; j += 1) {
      const bx = getX(series[j], j);
      const by = getY(series[j]);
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

export function buildMarketTimelineSeries(series) {
  const rows = Array.isArray(series)
    ? series.filter((row) => Number.isFinite(Number(row.marketTimeSec)) && Number(row.marketTimeSec) > 0)
    : [];

  const latestByTime = new Map();
  for (const row of rows) {
    const time = Number(row.marketTimeSec);
    const prev = latestByTime.get(time);
    if (!prev || Number(row.seq ?? 0) >= Number(prev.seq ?? 0)) {
      latestByTime.set(time, row);
    }
  }

  return Array.from(latestByTime.values())
    .sort((a, b) => Number(a.marketTimeSec) - Number(b.marketTimeSec))
    .map((row) => ({
      ...row,
      axisMode: AXIS_MODES.MARKET_UTC,
      time: Number(row.marketTimeSec),
      mid: Number(row.mid_price),
      marketSpread: row.market_spread == null ? null : Number(row.market_spread),
      quotedSpread: row.quoted_spread == null ? null : Number(row.quoted_spread),
    }));
}

export function buildExecutionMarkers(series) {
  const markers = [];
  if (!Array.isArray(series)) return markers;

  for (const row of series) {
    for (const trade of row.executed_trades || []) {
      const time = Number(trade.data_ts ?? row.marketTimeSec);
      const price = Number(trade.price);
      const volume = Number(trade.volume);
      const side = String(trade.side || "").toLowerCase();
      if (!Number.isFinite(time) || time <= 0 || !Number.isFinite(price)) continue;
      if (side !== "buy" && side !== "sell") continue;
      markers.push({
        time,
        price,
        volume: Number.isFinite(volume) ? volume : null,
        side,
        kind: trade.kind || null,
        episodeId: row.episode_id,
        streamIdx: row.stream_idx,
        tradeIdx: trade.trade_idx ?? markers.length,
      });
    }
  }

  return markers.sort((a, b) => a.time - b.time || a.tradeIdx - b.tradeIdx);
}

export function buildMarketSortedSeries(series, valueKeys) {
  const rows = buildMarketTimelineSeries(series);
  if (rows.length === 0) return [];

  const result = [];
  let prevEp = null;
  let prevTime = null;
  for (const row of rows) {
    const ep = row.episode_id === null || row.episode_id === undefined ? null : String(row.episode_id);
    const time = Number(row.marketTimeSec);
    if (prevEp !== null && ep !== null && prevEp !== ep && prevTime !== null && time > prevTime) {
      const gap = { marketTimeSec: prevTime + (time - prevTime) / 2 };
      for (const key of valueKeys) gap[key] = null;
      result.push(gap);
    }
    result.push(row);
    prevEp = ep ?? prevEp;
    prevTime = time;
  }
  return result;
}

export function buildValidationSeries(validationEvents) {
  if (!Array.isArray(validationEvents) || validationEvents.length === 0) return [];

  const singleRun = filterToActiveRun(validationEvents);
  return [...singleRun]
    .sort(
      (a, b) =>
        Number(a.val_idx ?? a.train_step ?? 0) - Number(b.val_idx ?? b.train_step ?? 0)
    )
    .map((event, idx) => ({
      val_idx: Number(event.val_idx ?? idx),
      train_step: Number(event.train_step ?? 0),
      train_episode_id: Number(event.train_episode_id ?? 0),
      val_mean_pnl: Number(event.val_mean_pnl),
      val_mean_pnl_ema: Number(event.val_mean_pnl_ema),
      val_cumulative_pnl: Number(event.val_cumulative_pnl),
      val_episodes_count: Number(event.val_episodes_count ?? 0),
      is_new_best: Boolean(event.is_new_best),
    }));
}

export function summarizeValidationSeries(items) {
  if (!Array.isArray(items) || items.length === 0) {
    return { count: 0, latest_mean_pnl: null, latest_ema: null, best_ema: null };
  }
  const latest = items[items.length - 1];
  let bestEma = -Infinity;
  for (const item of items) {
    if (Number.isFinite(item.val_mean_pnl_ema)) {
      bestEma = Math.max(bestEma, item.val_mean_pnl_ema);
    }
  }
  return {
    count: items.length,
    latest_mean_pnl: Number.isFinite(latest.val_mean_pnl) ? latest.val_mean_pnl : null,
    latest_ema: Number.isFinite(latest.val_mean_pnl_ema) ? latest.val_mean_pnl_ema : null,
    best_ema: Number.isFinite(bestEma) ? bestEma : null,
  };
}

export function buildPpoSeries(ppoEvents) {
  if (!Array.isArray(ppoEvents) || ppoEvents.length === 0) return [];

  const singleRun = filterToActiveRun(ppoEvents);
  return [...singleRun]
    .sort((a, b) => Number(a.ppo_updates ?? 0) - Number(b.ppo_updates ?? 0))
    .map((event) => ({
      ppo_updates: Number(event.ppo_updates ?? 0),
      train_step: Number(event.train_step ?? 0),
      train_episode_id: Number(event.train_episode_id ?? 0),
      ppo_batch_size: Number(event.ppo_batch_size ?? 0),
      pi_loss: Number(event.pi_loss),
      v_loss: Number(event.v_loss),
      entropy: Number(event.entropy),
      approx_kl: Number(event.approx_kl),
      clip_fraction: Number(event.clip_fraction),
      learning_rate: Number(event.learning_rate),
      a1_mean: Number(event.a1_mean),
      a1_std: Number(event.a1_std),
      a2_mean: Number(event.a2_mean),
      a2_std: Number(event.a2_std),
    }));
}

export function summarizePpoSeries(items) {
  if (!Array.isArray(items) || items.length === 0) {
    return { count: 0, latest_lr: null, latest_kl: null, latest_entropy: null };
  }
  const latest = items[items.length - 1];
  return {
    count: items.length,
    latest_lr: Number.isFinite(latest.learning_rate) ? latest.learning_rate : null,
    latest_kl: Number.isFinite(latest.approx_kl) ? latest.approx_kl : null,
    latest_entropy: Number.isFinite(latest.entropy) ? latest.entropy : null,
  };
}

export function buildEpisodePnL(series) {
  const byEp = new Map();
  for (const row of series || []) {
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
  return Array.from(byEp.values()).sort((a, b) => a.episode_label - b.episode_label);
}

export function summarizeEpisodePnL(items) {
  if (!Array.isArray(items) || items.length === 0) {
    return { total: 0, positive: 0, negative: 0, neutral: 0, mean: 0, winRate: 0 };
  }
  let positive = 0;
  let negative = 0;
  let neutral = 0;
  let sum = 0;
  for (const item of items) {
    sum += item.pnl;
    if (item.pnl > 0) positive += 1;
    else if (item.pnl < 0) negative += 1;
    else neutral += 1;
  }
  const decisive = positive + negative;
  return {
    total: items.length,
    positive,
    negative,
    neutral,
    mean: sum / items.length,
    winRate: decisive === 0 ? 0 : positive / decisive,
  };
}
