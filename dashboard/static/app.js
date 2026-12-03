const state = {
  autoTimer: null,
  priceChart: null,
  candleSeries: null,
  ema20Series: null,
  ema50Series: null,
  priceLines: [],
  equityChart: null,
  equitySeries: null,
  eventSource: null,
  lastClosedCandleTime: null,
  latestFormingCandle: null,
  liveHourStart: null,
  hourRolloverTimer: null,
  allOosTrades: [],
  filteredOosTrades: [],
  oosPage: 1,
  oosStrategy: null,
};

function fmtNum(val, digits = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

function fmtUtcWib(utcText) {
  if (!utcText) return "—";
  const iso = utcText.replace(" UTC", ":00Z").replace(" ", "T");
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return utcText;
  const wib = new Intl.DateTimeFormat("id-ID", {
    timeZone: "Asia/Jakarta",
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(dt);
  return `${utcText} · ${wib} WIB`;
}

function showBanner(msg, isInfo = false) {
  const el = document.getElementById("alert-banner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.toggle("info", isInfo);
  el.classList.remove("hidden");
}

function initPriceChart() {
  const container = document.getElementById("price-chart");
  if (typeof window.LightweightCharts === "undefined") {
    container.innerHTML = `<p class="muted-text" style="padding:16px;">Chart library CDN tidak terjangkau; data sinyal dan tabel tetap aktif.</p>`;
    return;
  }
  if (state.priceChart) return;

  const width = container.clientWidth || 760;
  const height = container.clientHeight || 410;

  const chart = window.LightweightCharts.createChart(container, {
    width,
    height,
    layout: {
      background: { color: "#ffffff" },
      textColor: "#2f737d",
      fontFamily: '"JetBrains Mono", monospace',
      fontSize: 12,
    },
    grid: {
      vertLines: { color: "#eef3f1" },
      horzLines: { color: "#eef3f1" },
    },
    timeScale: {
      timeVisible: true,
      secondsVisible: false,
      borderColor: "#d5e0dd",
      rightOffset: 3,
    },
    rightPriceScale: {
      borderColor: "#d5e0dd",
    },
    crosshair: {
      mode: window.LightweightCharts.CrosshairMode.Normal,
    },
  });

  state.priceChart = chart;
  state.candleSeries = chart.addCandlestickSeries({
    upColor: "#0d7a5f",
    downColor: "#b42318",
    borderVisible: false,
    wickUpColor: "#0d7a5f",
    wickDownColor: "#b42318",
  });
  state.ema20Series = chart.addLineSeries({
    color: "#06525c",
    lineWidth: 2,
    priceLineVisible: false,
    lastValueVisible: false,
  });
  state.ema50Series = chart.addLineSeries({
    color: "#9a6b1e",
    lineWidth: 2,
    priceLineVisible: false,
    lastValueVisible: false,
  });

  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => {
      if (container.clientWidth > 0 && container.clientHeight > 0) {
        chart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
        chart.timeScale().fitContent();
      }
    }).observe(container);
  }
}

function updatePriceChart(candles, sig) {
  initPriceChart();
  if (!state.priceChart || !state.candleSeries || !candles || candles.length === 0) return;

  state.candleSeries.setData(
    candles.map((c) => ({
      time: c.time,
      open: c.open,
      high: c.high,
      low: c.low,
      close: c.close,
    }))
  );
  state.ema20Series.setData(
    candles.filter((c) => c.ema20 !== null).map((c) => ({ time: c.time, value: c.ema20 }))
  );
  state.ema50Series.setData(
    candles.filter((c) => c.ema50 !== null).map((c) => ({ time: c.time, value: c.ema50 }))
  );

  for (const pl of state.priceLines) {
    state.candleSeries.removePriceLine(pl);
  }
  state.priceLines = [];

  if (sig && sig.signal !== "HOLD" && sig.setup) {
    const { entry_ref, stop_loss, take_profit } = sig.setup;
    if (entry_ref) {
      state.priceLines.push(
        state.candleSeries.createPriceLine({
          price: entry_ref,
          color: "#06525c",
          lineWidth: 1,
          lineStyle: window.LightweightCharts.LineStyle.Dashed,
          title: "ENTRY",
        })
      );
    }
    if (stop_loss) {
      state.priceLines.push(
        state.candleSeries.createPriceLine({
          price: stop_loss,
          color: "#b42318",
          lineWidth: 1,
          lineStyle: window.LightweightCharts.LineStyle.Solid,
          title: "SL",
        })
      );
    }
    if (take_profit) {
      state.priceLines.push(
        state.candleSeries.createPriceLine({
          price: take_profit,
          color: "#0d7a5f",
          lineWidth: 1,
          lineStyle: window.LightweightCharts.LineStyle.Solid,
          title: "TP",
        })
      );
    }
  }

  const last = candles[candles.length - 1];
  state.lastClosedCandleTime = Number(last.time);
  let displayBar = last;
  if (
    state.latestFormingCandle &&
    Number(state.latestFormingCandle.time) >= state.lastClosedCandleTime
  ) {
    state.candleSeries.update(state.latestFormingCandle);
    displayBar = state.latestFormingCandle;
  }
  const barPrefix =
    displayBar === state.latestFormingCandle ? "Live H1 · " : "";
  document.getElementById("chart-last-ohlc").textContent =
    `${barPrefix}O:${fmtNum(displayBar.open)} H:${fmtNum(displayBar.high)} L:${fmtNum(displayBar.low)} C:${fmtNum(displayBar.close)}`;

  const container = document.getElementById("price-chart");
  if (container.clientWidth > 0 && container.clientHeight > 0) {
    state.priceChart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
  }
  state.priceChart.timeScale().fitContent();
}

function fmtWibTimeOnly(unixSec) {
  if (!unixSec) return "—";
  const dt = new Date(Number(unixSec) * 1000);
  if (Number.isNaN(dt.getTime())) return "—";
  return new Intl.DateTimeFormat("id-ID", {
    timeZone: "Asia/Jakarta",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).format(dt);
}

function applyLiveQuote(ev) {
  if (!ev || typeof ev !== "object") return;

  const metaEl = document.getElementById("live-tick-meta");
  const status = ev.status || "connecting";
  if (metaEl) {
    metaEl.className = `live-meta mono ${status}`;
    if (status === "live") {
      const wibTime = fmtWibTimeOnly(ev.timestamp);
      metaEl.textContent = `Live tick · ${wibTime} WIB · Candle berjalan (sinyal tetap H1 tertutup)`;
    } else if (status === "reconnecting") {
      metaEl.textContent = "Stream mencoba tersambung ulang...";
    } else if (status === "offline") {
      metaEl.textContent = "Stream WebSocket nonaktif (mode REST H1 tertutup)";
    } else {
      metaEl.textContent = "Menghubungkan stream harga live XAU/USD...";
    }
  }

  if (typeof ev.price === "number" && Number.isFinite(ev.price)) {
    const refEl = document.getElementById("ref-price");
    if (refEl) {
      refEl.textContent = `$${fmtNum(ev.price, 2)}`;
      refEl.classList.remove("tick-up", "tick-down");
      if (typeof ev.prev_price === "number" && Number.isFinite(ev.prev_price)) {
        if (ev.price > ev.prev_price) refEl.classList.add("tick-up");
        else if (ev.price < ev.prev_price) refEl.classList.add("tick-down");
      }
    }
  }

  if (ev.forming_candle && typeof ev.forming_candle === "object") {
    const fc = ev.forming_candle;
    const bar = {
      time: Number(fc.time),
      open: Number(fc.open),
      high: Number(fc.high),
      low: Number(fc.low),
      close: Number(fc.close),
    };
    if (Number.isFinite(bar.time) && Number.isFinite(bar.close)) {
      state.latestFormingCandle = bar;
      if (
        state.candleSeries &&
        state.lastClosedCandleTime !== null &&
        bar.time >= state.lastClosedCandleTime
      ) {
        state.candleSeries.update(bar);
        const ohlcEl = document.getElementById("chart-last-ohlc");
        if (ohlcEl) {
          ohlcEl.textContent =
            `Live H1 · O:${fmtNum(bar.open)} H:${fmtNum(bar.high)} L:${fmtNum(bar.low)} C:${fmtNum(bar.close)}`;
        }
      }
    }
  }

  const evHour = ev.forming_candle && ev.forming_candle.time
    ? Number(ev.forming_candle.time)
    : (ev.timestamp ? Math.floor(Number(ev.timestamp) / 3600) * 3600 : null);
  if (evHour !== null && Number.isFinite(evHour)) {
    if (state.liveHourStart === null) {
      state.liveHourStart = evHour;
    } else if (evHour > state.liveHourStart) {
      state.liveHourStart = evHour;
      if (state.hourRolloverTimer) {
        clearTimeout(state.hourRolloverTimer);
      }
      state.hourRolloverTimer = setTimeout(() => {
        loadOverview();
      }, 25_000);
    }
  }
}

function connectLiveStream() {
  if (typeof window.EventSource === "undefined") return;
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }

  const es = new EventSource("/api/stream");
  state.eventSource = es;

  es.onmessage = (msg) => {
    try {
      const payload = JSON.parse(msg.data);
      applyLiveQuote(payload);
    } catch (err) {
      console.error("Invalid live quote payload:", err);
    }
  };

  es.onerror = () => {
    const metaEl = document.getElementById("live-tick-meta");
    if (metaEl) {
      metaEl.className = "live-meta mono reconnecting";
      metaEl.textContent = "Stream terputus, menyambung ulang...";
    }
  };
}

function renderOverviewSignal(sig) {
  if (!sig) return;

  document.getElementById("candle-time-badge").textContent =
    `Candle H1 tertutup · ${fmtUtcWib(sig.candle_open_utc)}`;
  const badge = document.getElementById("signal-badge");
  badge.textContent = sig.signal;
  badge.className = `verdict-pill ${sig.signal.toLowerCase()}`;

  document.getElementById("signal-reason").textContent = sig.status_reason;
  const primLabel = sig.primary_label || "EMA+ADX";
  document.getElementById("primary-status").innerHTML =
    `Primary ${primLabel}: <span class="mono">${sig.primary_signal}</span> · ATR14 / Spread: <span id="atr-spread" class="mono">$${fmtNum(sig.atr_14)} / ${sig.spread_points} pts</span>`;

  const thr = Number(sig.threshold || 0.34);
  document.getElementById("threshold-val").textContent = fmtNum(thr, 2);
  document.getElementById("prob-threshold-marker").style.left = `${Math.min(100, thr * 100)}%`;

  const wif = sig.what_if_probs || {};
  const pActive = sig.meta_win_prob !== null ? sig.meta_win_prob : Math.max(wif.BUY || 0, wif.SELL || 0);
  document.getElementById("prob-display").textContent =
    sig.meta_win_prob !== null ? `${fmtNum(sig.meta_win_prob, 3)}` : `What-If ${fmtNum(pActive, 3)}`;
  document.getElementById("prob-fill").style.width = `${Math.min(100, Math.max(0, pActive * 100))}%`;
  document.getElementById("whatif-row").textContent =
    `What-If BUY: ${fmtNum(wif.BUY, 3)} · What-If SELL: ${fmtNum(wif.SELL, 3)}`;

  const setup = sig.setup || {};
  const slLabelEl = document.getElementById("plan-sl-label");
  const tpLabelEl = document.getElementById("plan-tp-label");
  const rrEl = document.getElementById("plan-rr");
  if (slLabelEl) slLabelEl.textContent = `Stop loss (${fmtNum(setup.sl_atr_mult ?? 1.5, 1)} ATR)`;
  if (tpLabelEl) tpLabelEl.textContent = `Take profit (${fmtNum(setup.tp_atr_mult ?? 3.6, 1)} ATR)`;
  if (rrEl) rrEl.textContent = `1 : ${fmtNum(setup.rr_ratio ?? 2.4, 2)} · Maks ${setup.max_horizon_hours ?? 48} jam`;
  document.getElementById("ref-price").textContent = `$${fmtNum(sig.reference_price)}`;
  document.getElementById("plan-entry").textContent = `$${fmtNum(setup.entry_ref)}`;
  const slDistUsd = Number(setup.sl_distance_usd ?? 0);
  const sniperNote =
    sig.strategy === "phase4_sniper"
      ? ` · 0.01 lot: ${slDistUsd <= 35 ? "OK <= $35" : "TINGGI > $35"}`
      : "";
  if (sig.signal !== "HOLD") {
    document.getElementById("plan-sl").textContent =
      `$${fmtNum(setup.stop_loss)} (-$${fmtNum(setup.sl_distance_usd)}${sniperNote})`;
    document.getElementById("plan-tp").textContent =
      `$${fmtNum(setup.take_profit)} (+$${fmtNum(setup.tp_distance_usd)})`;
    document.getElementById("plan-lots").textContent =
      `${fmtNum(setup.suggested_lots, 2)} lot (${fmtNum(setup.effective_risk_pct, 2)}% / $${fmtNum(setup.risk_usd, 0)})`;
  } else {
    document.getElementById("plan-sl").textContent = `-$${fmtNum(setup.sl_distance_usd)} (ref${sniperNote})`;
    document.getElementById("plan-tp").textContent = `+$${fmtNum(setup.tp_distance_usd)} (ref)`;
    document.getElementById("plan-lots").textContent = `0.00 lot (HOLD)`;
  }

  const wk = sig.weekend_guard || {};
  const wkEl = document.getElementById("weekend-pill");
  wkEl.textContent = wk.is_blocked ? "Blocked" : "Clear";
  wkEl.className = `state-chip ${wk.is_blocked ? "blocked" : "clear"}`;

  const sg = sig.session_guard || {};
  const d1g = sig.d1_sell_guard || {};
  const sgEl = document.getElementById("session-pill");
  if (sgEl) {
    if (d1g.is_blocked) {
      sgEl.textContent = "Blocked (SELL vs D1↑)";
      sgEl.className = "state-chip blocked";
    } else if (!sg.non_asia_only) {
      sgEl.textContent = "Semua Jam";
      sgEl.className = "state-chip neutral";
    } else if (sg.is_blocked) {
      sgEl.textContent = "Blocked (Asia)";
      sgEl.className = "state-chip blocked";
    } else {
      sgEl.textContent = d1g.enabled ? "Clear (07–23 · D1↓)" : "Clear (07–23 UTC)";
      sgEl.className = "state-chip clear";
    }
  }

  const news = sig.news_filter || {};
  const newsEl = document.getElementById("news-pill");
  newsEl.textContent = news.is_blocked ? "Blocked" : "Clear";
  newsEl.className = `state-chip ${news.is_blocked ? "blocked" : "clear"}`;
  document.getElementById("news-source-badge").textContent = news.source || "—";

  const newsList = document.getElementById("news-list");
  const events = (news.blocking_events && news.blocking_events.length > 0)
    ? news.blocking_events
    : (news.upcoming_events || []);
  if (events.length === 0) {
    newsList.innerHTML = `<li class="muted-text">Tidak ada rilis High-Impact USD dalam 72 jam ke depan.</li>`;
  } else {
    newsList.innerHTML = events
      .slice(0, 4)
      .map(
        (ev) => `<li>
          <span>${ev.title}</span>
          <span class="mono muted-inline">${ev.time_utc}</span>
        </li>`
      )
      .join("");
  }

  document.getElementById("shap-target-badge").textContent = sig.explained_for || "—";
  const drivers = sig.top_drivers || [];
  const maxAbs = Math.max(0.01, ...drivers.map((d) => Math.abs(d.shap_contrib)));
  document.getElementById("shap-list").innerHTML = drivers
    .map((d) => {
      const pct = Math.min(100, (Math.abs(d.shap_contrib) / maxAbs) * 100);
      const fillCls = d.shap_contrib >= 0 ? "shap-fill-pos" : "shap-fill-neg";
      const valCls = d.shap_contrib >= 0 ? "tone-pos" : "tone-neg";
      return `<div class="shap-item">
        <div class="shap-top">
          <span class="mono">${d.feature} <span class="muted-inline">(${fmtNum(d.value, 3)})</span></span>
          <span class="mono ${valCls}">${d.shap_contrib >= 0 ? "+" : ""}${fmtNum(d.shap_contrib, 4)}</span>
        </div>
        <div class="shap-track">
          <div class="${fillCls}" style="width: ${pct}%"></div>
        </div>
      </div>`;
    })
    .join("");

  const ctx = sig.context || {};
  const reg = sig.regime || {};
  const cells = [
    ["H1 EMA20/50", `${fmtNum(ctx.h1_ema_diff_atr, 2)} ATR`],
    ["H4 EMA20/50", `${fmtNum(ctx.h4_ema_diff_atr, 2)} ATR`],
    ["D1 EMA20/50", `${fmtNum(ctx.d1_ema_diff_atr, 2)} ATR`],
    ["H1 ADX(14)", fmtNum(ctx.h1_adx_14, 1)],
    ["H1 RSI(14)", fmtNum(ctx.h1_rsi_14, 1)],
    ["ER 24 / 72", `${fmtNum(reg.efficiency_ratio_24, 2)} / ${fmtNum(reg.efficiency_ratio_72, 2)}`],
    ["ATR Z-Score", fmtNum(reg.atr_zscore_100, 2)],
    reg.pullback_depth_atr !== null && reg.pullback_depth_atr !== undefined
      ? ["Pullback Depth", `${fmtNum(reg.pullback_depth_atr, 2)} ATR`]
      : ["Trend Age", `${reg.trend_age_bars ?? "—"} jam`],
  ];
  document.getElementById("regime-grid").innerHTML = cells
    .map(
      ([k, v]) =>
        `<div class="regime-item"><dt>${k}</dt><dd class="mono">${v}</dd></div>`
    )
    .join("");
}

function renderModelHealth(health) {
  if (!health) return;
  const status = String(health.status || "HEALTHY").toUpperCase();
  const statusCls = status === "CRITICAL" ? "status-critical" : status === "WARNING" ? "status-warning" : "status-healthy";

  const pill = document.getElementById("health-status-pill");
  const pillText = document.getElementById("health-status-text");
  if (pill && pillText) {
    pill.className = `health-pill ${statusCls}`;
    pillText.textContent = health.status_label || "Model Sehat";
  }

  const panel = document.getElementById("paper-health-panel");
  if (!panel) return;
  panel.className = `health-panel ${statusCls}`;

  const rollingText = health.rolling_ready
    ? `PF ${fmtNum(health.rolling_pf, 2)} · WR ${fmtNum((health.rolling_win_rate || 0) * 100, 1)}%`
    : `Warm-up (${health.rolling_sample_count ?? 0}/${health.rolling_window ?? 25} trade)`;
  const atrText =
    health.atr_current_usd !== null && health.atr_current_usd !== undefined
      ? `$${fmtNum(health.atr_current_usd, 2)} (${fmtNum(health.atr_ratio, 2)}x)`
      : "—";
  const triggers = health.triggers || [];
  const triggersHtml =
    triggers.length > 0
      ? `<ul class="health-triggers">${triggers
          .map(
            (t) =>
              `<li><strong class="mono">[${t.severity}]</strong> ${t.title} — <span class="muted">${t.detail}</span></li>`
          )
          .join("")}</ul>`
      : "";

  panel.innerHTML = `
    <div class="health-panel-head">
      <div class="health-panel-title">
        <span>Monitor Kesehatan Model (Lapis 1)</span>
        <span class="health-badge ${statusCls}">${status} · ${health.status_label || "Model Sehat"}</span>
      </div>
      <span class="mono muted-meta">Umur model: ${fmtNum(health.model_age_days || 0, 0)} / ${health.retrain_due_days ?? 180} hari</span>
    </div>
    <p class="health-rec">${health.recommendation || ""}</p>
    <div class="health-metrics-grid">
      <div class="health-metric">
        <div class="health-metric-label">Loss Streak Aktif</div>
        <div class="health-metric-val mono">${health.current_loss_streak ?? 0}x (maks ${health.max_loss_streak ?? 0}x)</div>
      </div>
      <div class="health-metric">
        <div class="health-metric-label">Drawdown Aktif</div>
        <div class="health-metric-val mono">${fmtNum(health.current_drawdown_pct || 0, 2)}% (maks ${fmtNum(health.max_drawdown_pct || 0, 2)}%)</div>
      </div>
      <div class="health-metric">
        <div class="health-metric-label">Rolling ${health.rolling_window ?? 25}-Trade</div>
        <div class="health-metric-val mono">${rollingText}</div>
      </div>
      <div class="health-metric">
        <div class="health-metric-label">ATR14 Drift vs $${fmtNum(health.atr_baseline_usd || 22, 0)}</div>
        <div class="health-metric-val mono">${atrText}</div>
      </div>
    </div>
    ${triggersHtml}
  `;
}

function renderPaperStatus(paper) {
  if (!paper) return;
  if (paper.model_health) renderModelHealth(paper.model_health);
  const cs = paper.closed_summary || {};
  const kpis = [
    ["Equity simulasi", `$${fmtNum(paper.current_equity, 2)}`],
    ["Return total", `${cs.total_return_pct >= 0 ? "+" : ""}${fmtNum(cs.total_return_pct, 2)}%`],
    ["Trade tertutup", `${cs.closed_trades ?? 0}`],
    ["Win rate", `${fmtNum((cs.win_rate || 0) * 100, 1)}%`],
    ["Profit factor", fmtNum(cs.profit_factor || 0, 2)],
    ["Max drawdown", `${fmtNum(cs.max_drawdown_pct || 0, 2)}%`],
  ];
  document.getElementById("paper-kpis").innerHTML = kpis
    .map(
      ([label, val]) => `<div class="kpi-cell">
        <div class="kpi-cell-label">${label}</div>
        <div class="kpi-cell-val mono">${val}</div>
      </div>`
    )
    .join("");

  const openEl = document.getElementById("paper-open-banner");
  if (paper.open_trade) {
    const ot = paper.open_trade;
    openEl.innerHTML = `<strong>Posisi terbuka #${ot.id}:</strong> <span class="mono">${ot.side} ${fmtNum(ot.lots, 2)} lot @ $${fmtNum(ot.eff_entry_price)} · SL $${fmtNum(ot.sl_price)} · TP $${fmtNum(ot.tp_price)} · Dibuka ${ot.entry_time_utc}</span>`;
    openEl.classList.remove("hidden");
  } else {
    openEl.classList.add("hidden");
  }

  const logs = paper.recent_logs || [];
  document.getElementById("paper-logs-body").innerHTML =
    logs.length === 0
      ? `<tr><td colspan="6" class="muted-text">Belum ada log sinyal.</td></tr>`
      : logs
          .map(
            (r) => `<tr>
              <td class="mono">${r.candle_open_utc}</td>
              <td class="mono">$${fmtNum(r.reference_price)}</td>
              <td class="mono">${r.primary_signal}</td>
              <td class="mono strong">${r.signal}</td>
              <td class="mono">${r.meta_win_prob !== null ? fmtNum(r.meta_win_prob, 3) : "—"}</td>
              <td class="mono">${r.action_taken}</td>
            </tr>`
          )
          .join("");

  const closedTrades = paper.closed_trades || [];
  document.getElementById("paper-trades-body").innerHTML =
    closedTrades.length === 0
      ? `<tr><td colspan="6" class="muted-text">Belum ada paper trade tertutup.</td></tr>`
      : closedTrades
          .map((t) => {
            const cls = t.pnl_usd >= 0 ? "tone-pos" : "tone-neg";
            return `<tr>
              <td class="mono">${t.side}</td>
              <td class="mono">$${fmtNum(t.eff_entry_price)}</td>
              <td class="mono">$${fmtNum(t.eff_exit_price)}</td>
              <td class="mono">${t.exit_reason}</td>
              <td class="mono ${cls}">${t.pnl_usd >= 0 ? "+" : ""}$${fmtNum(t.pnl_usd)}</td>
              <td class="mono ${cls}">${t.r_multiple >= 0 ? "+" : ""}${fmtNum(t.r_multiple, 2)}R</td>
            </tr>`;
          })
          .join("");
}

function renderEquityChart(curve) {
  const container = document.getElementById("equity-chart");
  if (typeof window.LightweightCharts === "undefined") {
    container.innerHTML = `<p class="muted-meta" style="padding:16px;">Chart library CDN tidak terjangkau.</p>`;
    return;
  }

  if (!state.equityChart) {
    const width = container.clientWidth || 700;
    const height = container.clientHeight || 300;
    const chart = window.LightweightCharts.createChart(container, {
      width,
      height,
      layout: {
        background: { color: "#05444d" },
        textColor: "#c1d0d2",
        fontFamily: '"JetBrains Mono", monospace',
        fontSize: 12,
      },
      grid: {
        vertLines: { color: "#155761" },
        horzLines: { color: "#155761" },
      },
      timeScale: {
        timeVisible: true,
        secondsVisible: false,
        borderColor: "#205d66",
      },
      rightPriceScale: {
        borderColor: "#205d66",
      },
    });
    state.equityChart = chart;
    state.equitySeries = chart.addAreaSeries({
      lineColor: "#f7f9f8",
      topColor: "rgba(247, 249, 248, 0.24)",
      bottomColor: "rgba(247, 249, 248, 0.02)",
      lineWidth: 2,
    });
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(() => {
        if (container.clientWidth > 0 && container.clientHeight > 0) {
          chart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
          chart.timeScale().fitContent();
        }
      }).observe(container);
    }
  }

  if (curve && curve.length > 0) {
    state.equitySeries.setData(curve.map((pt) => ({ time: pt.time, value: pt.equity })));
    if (container.clientWidth > 0 && container.clientHeight > 0) {
      state.equityChart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
    }
    state.equityChart.timeScale().fitContent();
  }
}

function renderBacktest(data) {
  const scaled = data.selected_pure_lgbm_scaled_same_thr || {};
  const fixed = data.selected_pure_lgbm_fixed || {};
  const unfilt = data.unfiltered_ema_adx || {};
  const oosSpan = data.oos_span || {};
  const sLabel = data.strategy_label || "Pure LightGBM";
  const bLabel = data.baseline_label || "Unfiltered Primary";
  const thrText = fmtNum(scaled.threshold ?? 0.34, 2);

  document.getElementById("bt-span-badge").textContent = `${oosSpan.start || "—"} → ${oosSpan.end || "—"}`;
  const eqTitleEl = document.getElementById("bt-eq-title");
  if (eqTitleEl) {
    eqTitleEl.textContent = `Kurva ekuitas OOS (${sLabel} Scaled · thr=${thrText})`;
  }

  const cards = [
    [`${sLabel} Scaled (thr ${thrText} · 0.5x–1.5x)`, scaled],
    [`${sLabel} Fixed (thr ${thrText} · 1.0% risiko)`, fixed],
    [`${bLabel} (1.0% risiko tetap)`, unfilt],
  ];
  document.getElementById("bt-comparison-cards").innerHTML = cards
    .map(
      ([title, m]) => `<div class="bt-kpi-cell">
        <div class="bt-kpi-title">${title}</div>
        <div class="bt-kpi-main mono">PF ${fmtNum(m.profit_factor, 3)} · Return ${m.total_return_pct >= 0 ? "+" : ""}${fmtNum(m.total_return_pct, 2)}%</div>
        <div class="bt-kpi-sub mono">${m.total_trades} trades · Win ${fmtNum((m.win_rate || 0) * 100, 1)}% · MaxDD ${fmtNum(m.max_drawdown_pct, 2)}% · Sharpe ${fmtNum(m.sharpe_daily, 3)}</div>
      </div>`
    )
    .join("");

  const modelsComp = data.all_models_comparison || [];
  const modelsBody = document.getElementById("bt-models-body");
  if (modelsBody) {
    modelsBody.innerHTML = modelsComp
      .map((m) => {
        const retCls = (m.total_return_pct ?? 0) >= 0 ? "tone-pos" : "tone-neg";
        const rowCls = m.key === (data.strategy || "phase4") ? "row-active" : "";
        return `<tr class="${rowCls}">
          <td class="strong">${m.name}</td>
          <td class="muted-meta">${m.regime}</td>
          <td class="mono">${m.total_trades ?? "—"}</td>
          <td class="mono">${m.win_rate != null ? fmtNum(m.win_rate * 100, 2) + "%" : "—"}</td>
          <td class="mono">${fmtNum(m.profit_factor, 3)}</td>
          <td class="mono ${retCls}">${m.total_return_pct >= 0 ? "+" : ""}${fmtNum(m.total_return_pct, 2)}%</td>
          <td class="mono">${fmtNum(m.max_drawdown_pct, 2)}%</td>
          <td class="mono">${m.sharpe_daily >= 0 ? "+" : ""}${fmtNum(m.sharpe_daily, 3)}</td>
          <td><span class="status-pill-inv">${m.status}</span></td>
        </tr>`;
      })
      .join("");
  }

  const yearly = scaled.yearly_summary || [];
  const maxAbsPnl = Math.max(100, ...yearly.map((y) => Math.abs(y.net_pnl_usd)));
  document.getElementById("yearly-bars").innerHTML = yearly
    .map((y) => {
      const pct = Math.min(100, (Math.abs(y.net_pnl_usd) / maxAbsPnl) * 100);
      const barCls = y.net_pnl_usd >= 0 ? "inv-bar-pos" : "inv-bar-neg";
      const txtCls = y.net_pnl_usd >= 0 ? "tone-pos" : "tone-neg";
      return `<div class="bar-row">
        <span class="mono strong">${y.year}</span>
        <div class="inv-bar-track"><div class="${barCls}" style="width: ${pct}%"></div></div>
        <span class="mono ${txtCls}" style="text-align:right;">${y.net_pnl_usd >= 0 ? "+" : ""}$${fmtNum(y.net_pnl_usd, 0)} (${fmtNum(y.profit_factor, 2)})</span>
      </div>`;
    })
    .join("");

  const feats = data.top_features || [];
  const maxImp = Math.max(1, ...feats.map((f) => f.importance));
  document.getElementById("top-features-list").innerHTML = feats
    .map((f) => {
      const pct = Math.min(100, (f.importance / maxImp) * 100);
      return `<div class="bar-row">
        <span class="mono">${f.feature}</span>
        <div class="inv-bar-track"><div class="inv-bar-light" style="width: ${pct}%"></div></div>
        <span class="mono muted-meta" style="text-align:right;">${f.importance}</span>
      </div>`;
    })
    .join("");

  state.allOosTrades = data.all_trades || data.recent_trades || [];
  const nextStrategy = data.strategy || "phase4";
  const fromEl = document.getElementById("filter-date-from");
  const toEl = document.getElementById("filter-date-to");
  if (fromEl && toEl) {
    if (state.allOosTrades.length > 0) {
      const entryDates = state.allOosTrades.map((t) => t.entry_date).filter(Boolean).sort();
      const exitDates = state.allOosTrades.map((t) => t.exit_date).filter(Boolean).sort();
      const minDate = entryDates[0] || "";
      const maxDate = exitDates[exitDates.length - 1] || "";
      fromEl.min = minDate;
      fromEl.max = maxDate;
      toEl.min = minDate;
      toEl.max = maxDate;
    }
    if (state.oosStrategy !== nextStrategy) {
      fromEl.value = "";
      toEl.value = "";
    }
  }
  state.oosStrategy = nextStrategy;
  state.oosPage = 1;
  applyOosTradeFilters();

  renderEquityChart(data.equity_curve || []);
}

function resetOosFilters() {
  const ids = [
    ["filter-date-from", ""],
    ["filter-date-to", ""],
    ["filter-side", "ALL"],
    ["filter-reason", "ALL"],
    ["filter-outcome", "ALL"],
    ["filter-sort", "newest"],
    ["filter-page-size", "50"],
  ];
  for (const [id, val] of ids) {
    const el = document.getElementById(id);
    if (el) el.value = val;
  }
  state.oosPage = 1;
  applyOosTradeFilters();
}

function applyOosTradeFilters() {
  const all = state.allOosTrades || [];
  const fromDate = document.getElementById("filter-date-from")?.value || "";
  const toDate = document.getElementById("filter-date-to")?.value || "";
  const sideVal = document.getElementById("filter-side")?.value || "ALL";
  const reasonVal = document.getElementById("filter-reason")?.value || "ALL";
  const outcomeVal = document.getElementById("filter-outcome")?.value || "ALL";
  const sortVal = document.getElementById("filter-sort")?.value || "newest";
  const pageSizeRaw = document.getElementById("filter-page-size")?.value || "50";

  let rows = all.filter((t) => {
    if (fromDate && (t.entry_date || "") < fromDate) return false;
    if (toDate && (t.exit_date || t.entry_date || "") > toDate) return false;
    if (sideVal !== "ALL" && t.side !== sideVal) return false;
    if (reasonVal !== "ALL" && t.exit_reason !== reasonVal) return false;
    if (outcomeVal === "PROFIT" && Number(t.pnl_usd) <= 0) return false;
    if (outcomeVal === "LOSS" && Number(t.pnl_usd) > 0) return false;
    return true;
  });

  rows = rows.slice();
  if (sortVal === "oldest") {
    rows.sort((a, b) => (a.trade_no || 0) - (b.trade_no || 0));
  } else if (sortVal === "pnl_desc") {
    rows.sort((a, b) => Number(b.pnl_usd) - Number(a.pnl_usd));
  } else if (sortVal === "pnl_asc") {
    rows.sort((a, b) => Number(a.pnl_usd) - Number(b.pnl_usd));
  } else if (sortVal === "prob_desc") {
    rows.sort((a, b) => Number(b.confidence) - Number(a.confidence));
  } else {
    rows.sort((a, b) => (b.trade_no || 0) - (a.trade_no || 0));
  }

  state.filteredOosTrades = rows;

  const summaryEl = document.getElementById("bt-filtered-summary");
  if (summaryEl) {
    if (rows.length === 0) {
      summaryEl.textContent = `Menampilkan 0 dari ${all.length} trade OOS (tidak ada data sesuai filter).`;
    } else {
      let wins = 0;
      let grossProfit = 0;
      let grossLoss = 0;
      let netPnl = 0;
      let swapSum = 0;
      let rSum = 0;
      for (const t of rows) {
        const pnl = Number(t.pnl_usd || 0);
        if (pnl > 0) {
          wins += 1;
          grossProfit += pnl;
        } else {
          grossLoss += Math.abs(pnl);
        }
        netPnl += pnl;
        swapSum += Number(t.swap_usd || 0);
        rSum += Number(t.r_multiple || 0);
      }
      const wr = (wins / rows.length) * 100;
      const pf = grossLoss > 0 ? grossProfit / grossLoss : grossProfit > 0 ? 99 : 0;
      const avgR = rSum / rows.length;
      const netSign = netPnl >= 0 ? "+" : "";
      const rSign = avgR >= 0 ? "+" : "";
      summaryEl.textContent =
        `Menampilkan ${rows.length} dari ${all.length} trade · Win Rate ${fmtNum(wr, 1)}% (${wins}W/${rows.length - wins}L) · ` +
        `PF ${fmtNum(pf, 2)} · Net ${netSign}$${fmtNum(netPnl, 2)} · Avg ${rSign}${fmtNum(avgR, 2)}R · Swap $${fmtNum(swapSum, 2)}`;
    }
  }

  const pageSize = pageSizeRaw === "all" ? Math.max(1, rows.length) : Number(pageSizeRaw || 50);
  const totalPages = Math.max(1, Math.ceil(rows.length / pageSize));
  if (state.oosPage > totalPages) state.oosPage = totalPages;
  if (state.oosPage < 1) state.oosPage = 1;

  const startIdx = (state.oosPage - 1) * pageSize;
  const pageRows = pageSizeRaw === "all" ? rows : rows.slice(startIdx, startIdx + pageSize);

  const tbody = document.getElementById("bt-trades-body");
  if (tbody) {
    tbody.innerHTML =
      pageRows.length === 0
        ? `<tr><td colspan="12" class="muted-meta" style="text-align:center;padding:18px;">Tidak ada trade yang cocok dengan filter aktif.</td></tr>`
        : pageRows
            .map((t) => {
              const cls = Number(t.pnl_usd) >= 0 ? "tone-pos" : "tone-neg";
              const pnlSign = Number(t.pnl_usd) >= 0 ? "+" : "";
              const rSign = Number(t.r_multiple) >= 0 ? "+" : "";
              return `<tr>
                <td class="mono muted-meta">${t.trade_no ?? "—"}</td>
                <td class="mono">${t.entry_time || "—"}</td>
                <td class="mono">${t.exit_time || "—"}</td>
                <td class="mono">${t.side}</td>
                <td class="mono">$${fmtNum(t.entry_price, 2)}</td>
                <td class="mono">$${fmtNum(t.exit_price, 2)}</td>
                <td class="mono">${fmtNum(t.confidence, 3)}</td>
                <td class="mono">${t.exit_reason}</td>
                <td class="mono muted-meta">$${fmtNum(t.swap_usd, 2)}</td>
                <td class="mono ${cls}">${pnlSign}$${fmtNum(t.pnl_usd, 2)}</td>
                <td class="mono ${cls}">${rSign}${fmtNum(t.r_multiple, 2)}R</td>
                <td class="mono">$${fmtNum(t.equity_after, 2)}</td>
              </tr>`;
            })
            .join("");
  }

  const pageInfo = document.getElementById("bt-page-info");
  if (pageInfo) {
    pageInfo.textContent =
      rows.length === 0
        ? "Halaman 0 / 0"
        : `Halaman ${state.oosPage} / ${totalPages} (${startIdx + 1}–${startIdx + pageRows.length} dari ${rows.length})`;
  }
  const prevBtn = document.getElementById("bt-prev-page");
  const nextBtn = document.getElementById("bt-next-page");
  if (prevBtn) prevBtn.disabled = state.oosPage <= 1 || rows.length === 0;
  if (nextBtn) nextBtn.disabled = state.oosPage >= totalPages || rows.length === 0;
}

function exportFilteredTradesCsv() {
  const rows = state.filteredOosTrades || [];
  if (rows.length === 0) {
    showBanner("Tidak ada data trade yang bisa diekspor.", true);
    return;
  }
  const headers = [
    "trade_no",
    "entry_time",
    "exit_time",
    "side",
    "entry_price",
    "exit_price",
    "sl_price",
    "tp_price",
    "confidence",
    "risk_pct_used",
    "exit_reason",
    "nights_held",
    "swap_usd",
    "pnl_usd",
    "r_multiple",
    "equity_after",
  ];
  const esc = (v) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [
    headers.join(","),
    ...rows.map((r) => headers.map((h) => esc(r[h])).join(",")),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `xauusd_${state.oosStrategy || "phase4"}_oos_trades.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

async function loadOverview() {
  const balance = Number(document.getElementById("input-balance").value || 10000);
  const risk = Number(document.getElementById("input-risk").value || 1.0);
  const fixedRisk = document.getElementById("select-sizing").value === "fixed";
  const strategy = document.getElementById("select-strategy")?.value || "phase4_sniper";

  const pill = document.getElementById("mt5-status-pill");
  const pillText = document.getElementById("mt5-status-text");

  try {
    const url = `/api/overview?balance=${encodeURIComponent(balance)}&risk=${encodeURIComponent(risk)}&fixed_risk=${fixedRisk}&strategy=${encodeURIComponent(strategy)}`;
    const res = await fetch(url);
    const data = await res.json();

    const isTD = data.data_provider === "twelvedata";
    const providerLabel = isTD ? "TwelveData" : "MetaTrader 5";
    const chartProviderEl = document.getElementById("chart-provider-label");
    if (chartProviderEl) {
      chartProviderEl.textContent = `XAUUSD · ${providerLabel}`;
    }

    if (data.mt5_connected) {
      pill.className = "mt5-pill status-ok";
      pillText.textContent = `${providerLabel} terhubung`;
      showBanner("");
      renderOverviewSignal(data.signal);
      updatePriceChart(data.candles, data.signal);
      if (data.live_quote) {
        applyLiveQuote(data.live_quote);
      }
    } else {
      pill.className = "mt5-pill status-err";
      pillText.textContent = `${providerLabel} terputus`;
      showBanner(`Gagal terhubung ke ${providerLabel}: ${data.error || "Unknown error"}`);
    }

    await loadPaperStatus();
  } catch (err) {
    pill.className = "mt5-pill status-err";
    pillText.textContent = "API error";
    showBanner(`Gagal memuat /api/overview: ${err.message}`);
  }
}

async function loadPaperStatus() {
  try {
    const res = await fetch("/api/paper/status");
    const paper = await res.json();
    renderPaperStatus(paper);
  } catch (err) {
    console.error("Failed loading paper status:", err);
  }
}

async function loadBacktest() {
  const strategy = document.getElementById("select-strategy")?.value || "phase4_sniper";
  try {
    const res = await fetch(`/api/backtest?strategy=${encodeURIComponent(strategy)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    renderBacktest(data);
  } catch (err) {
    showBanner(`Gagal memuat data backtest: ${err.message}`);
  }
}

async function triggerPaperStep() {
  const btnMain = document.getElementById("btn-paper-step");
  const btnNav = document.getElementById("btn-nav-paper");
  btnMain.disabled = true;
  btnNav.disabled = true;
  const balance = Number(document.getElementById("input-balance").value || 10000);
  const risk = Number(document.getElementById("input-risk").value || 1.0);
  try {
    const res = await fetch("/api/paper/step", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ balance, risk, ignore_news: false }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    const outcome = data.result.log_outcome;
    renderPaperStatus(data.result.status);
    showBanner(
      `Paper trader dijalankan: newly_logged=${outcome.newly_logged}, action=${outcome.action_taken}.`,
      true
    );
  } catch (err) {
    showBanner(`Catat paper trade gagal: ${err.message}`);
  } finally {
    btnMain.disabled = false;
    btnNav.disabled = false;
  }
}

function setupEvents() {
  document.getElementById("btn-refresh").addEventListener("click", loadOverview);
  document.getElementById("btn-paper-step").addEventListener("click", triggerPaperStep);
  document.getElementById("btn-nav-paper").addEventListener("click", triggerPaperStep);
  document.getElementById("select-sizing").addEventListener("change", loadOverview);
  const stratSelect = document.getElementById("select-strategy");
  if (stratSelect) {
    stratSelect.addEventListener("change", () => {
      loadOverview();
      loadBacktest();
    });
  }
  document.getElementById("toggle-auto").addEventListener("change", (e) => {
    if (state.autoTimer) {
      clearInterval(state.autoTimer);
      state.autoTimer = null;
    }
    if (e.target.checked) {
      state.autoTimer = setInterval(loadOverview, 60_000);
    }
  });

  const filterIds = [
    "filter-date-from",
    "filter-date-to",
    "filter-side",
    "filter-reason",
    "filter-outcome",
    "filter-sort",
    "filter-page-size",
  ];
  for (const id of filterIds) {
    const el = document.getElementById(id);
    if (el) {
      el.addEventListener("change", () => {
        state.oosPage = 1;
        applyOosTradeFilters();
      });
    }
  }
  const resetBtn = document.getElementById("btn-filter-reset");
  if (resetBtn) resetBtn.addEventListener("click", resetOosFilters);
  const exportBtn = document.getElementById("btn-export-csv");
  if (exportBtn) exportBtn.addEventListener("click", exportFilteredTradesCsv);
  const prevBtn = document.getElementById("bt-prev-page");
  if (prevBtn) {
    prevBtn.addEventListener("click", () => {
      if (state.oosPage > 1) {
        state.oosPage -= 1;
        applyOosTradeFilters();
      }
    });
  }
  const nextBtn = document.getElementById("bt-next-page");
  if (nextBtn) {
    nextBtn.addEventListener("click", () => {
      state.oosPage += 1;
      applyOosTradeFilters();
    });
  }
}

document.addEventListener("DOMContentLoaded", () => {
  setupEvents();
  loadOverview();
  loadBacktest();
  connectLiveStream();
});
