# XAUUSD H1 AI Quant Terminal (Phase 4.2 Sniper)

Sistem riset kuantitatif, generator sinyal live, web dashboard (`FastAPI` + `Lightweight Charts`), paper trader (`SQLite` + alert Gmail SMTP + monitor kesehatan model), dan auto-trader **DEMO-ONLY MetaTrader 5** untuk **XAUUSD (Emas) timeframe H1**.

---

## Arsitektur & Performa Model Juara (`Phase 4.2`)

Model utama produksi (**`phase4_sniper` / Phase 4.2**) dibangun melalui walk-forward kausal ketat (`11` expanding folds, embargo `50` bar, de-overlapped step `6` bar):

- **Primary Strategy:** Multi-timeframe `EMA(20/50)` + `ADX(14) > 20` (`XAUUSD H1` + konteks `H4`, `D1`, dan intermarket `XAGUSD`, `EURUSD`, `USDJPY`, `US500`).
- **Meta-Model (`Bag10 + Causal Temp`):** Rata-rata `10` seed `LGBMClassifier` (`seeds = [42..909]`) berbobot `|R-multiple|`, dikalibrasi dengan **Temperature Scaling 1D** (`Final T = 0.3562`) yang di-fit hanya pada *inner-validation* untuk menghilangkan kompresi probabilitas tanpa menggeser titik netral `0.50`.
- **Sniper Guards (`phase4_sniper`):**
  1. Threshold keyakinan `P(win) >= 0.52`.
  2. **Non-Asia Session Guard:** hanya entry di sesi aktif `07:00–23:59 UTC` (termasuk memblokir gap rollover harian yang jatuh ke `00:00–06:59 UTC`).
  3. **D1-Trend SELL Guard:** sinyal `SELL` hanya dieksekusi bila tren `D1` searah turun (`d1_ema_diff_atr < 0`).
  4. **Pre-Weekend & News Blackout:** tutup sebelum akhir pekan (`Jumat >= 20:00 UTC`) dan jeda saat berita USD *high-impact* (`-60 / +60` menit).
- **Triple-Barrier Risk/Reward:** `SL = 1.5 ATR(14)`, `TP = 3.6 ATR(14)` (`R:R = 1:2.4`), *max horizon* `48` jam, sudah memperhitungkan spread minimum `\$0.20`, slippage `\$0.10`/sisi, dan swap menginap `\$0.15/oz/malam`.

### Hasil Out-of-Sample Walk-Forward (`Phase 4.2 Sniper`)
| Mode Sizing | Total Trades | Win Rate | Profit Factor | Total Return | Max Drawdown | Sharpe (Daily) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Flat 1% Risk** | `188` | `45.74%` | `1.701` | **`+102.46%`** | `8.32%` | `+1.170` |
| **Prob-Scaled (0.5x–1.5x)** | `188` | `45.74%` | **`1.750`** | `+91.05%` | **`6.74%`** | `+1.124` |

> **Catatan Modal Kecil:** Karena harga emas berada di kisaran `\$3,600–\$4,900/oz` dengan SL `1.5 ATR` rata-rata `\$22–\$35` per `0.01 lot` (`1 oz`), modal `\$100` pada **Akun Standard** berisiko tinggi terkena margin call jika menghadapi beberapa SL beruntun. Untuk modal `\$100`, gunakan **Akun Cent (`10,000 USC`, `0.01 lot = 0.01 oz`, risiko `2%–5%`)**, atau gunakan minimal **`\$300–\$500`** untuk Akun Standard (`risiko 3%–5%`).

---

## Struktur Direktori

```text
├── config.py                     # Konfigurasi global (simbol, triple barrier, walk-forward, strategi, alert)
├── dashboard/
│   ├── app.py                    # Backend FastAPI (API overview, stream SSE, backtest, paper, health)
│   └── static/                   # Frontend HTML/CSS/JS terminal riset & chart live
├── src/
│   ├── data_loader.py            # Fetcher MT5 / TwelveData & loader Parquet
│   ├── features.py               # Feature engineering kausal MTF H1/H4/D1 & intermarket (39 fitur)
│   ├── primary_strategy.py       # Sinyal EMA+ADX & meta-features
│   ├── labeling.py               # Triple-barrier meta-labeling (termasuk swap & weekend close)
│   ├── backtester.py             # Event-driven backtester
│   ├── model.py                  # Walk-forward trainer (Phase 3, 3.5, Pullback, Phase 4, Phase 4.2)
│   ├── signal_engine.py          # Inferensi candle H1 terbaru + guards + SHAP drivers
│   ├── paper_trader.py           # Forward-test SQLite idempoten + email alert
│   ├── health_monitor.py         # Deteksi drift ATR, loss streak, & model age (Lapis 1)
│   ├── mt5_executor.py           # Auto-trader MT5 lokal (HARD-LOCKED khusus akun DEMO)
│   ├── news_filter.py            # Kalender berita ekonomi USD
│   ├── twelvedata_client.py      # Client HTTP + cache untuk VPS Linux
│   ├── live_price_stream.py      # Hub WebSocket tick XAU/USD real-time -> SSE
│   └── email_notifier.py         # Notifikasi Gmail SMTP App Password
├── scripts/                      # CLI training, riset walk-forward, sinyal, dashboard, paper, & MT5 demo
└── tests/                        # Unit tests (no-leakage, API, health monitor, email, MT5 guards)
```

> Folder `.env`, database runtime `data/*.db`, `data/cache/`, dan artifak riset eksperimental di-ignore oleh `.gitignore`. Namun dataset historis `data/raw/*.parquet` dan model produksi (`phase42_*`, `phase4_*`, `phase35_*`, `pb_*`) **sudah disertakan di repo** sehingga pengujian di **Linux tanpa MetaTrader 5** dapat langsung dijalankan.

---

## 1. Instalasi & Konfigurasi

### Windows (Penggunaan Lokal + MetaTrader 5)
1. Clone repository & buat virtual environment Python `3.11+` / `3.12`:
   ```powershell
   git clone https://github.com/amayonaise/ai-xauusd.git
   cd ai-xauusd
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Salin template environment dan sesuaikan:
   ```powershell
   Copy-Item .env.example .env
   ```
   Isi `.env` sesuai kebutuhan:
   - **Feed Lokal MT5:** `DATA_PROVIDER=mt5` dan kosongkan `TWELVEDATA_API_KEY`. Pastikan terminal MetaTrader 5 terbuka & login ke akun **DEMO**.
   - **Feed Cloud / Linux VPS:** `DATA_PROVIDER=twelvedata` dan isi `TWELVEDATA_API_KEY=...`.
   - **Auth Dashboard (opsional):** isi `DASHBOARD_USER` & `DASHBOARD_PASSWORD` untuk mengaktifkan HTTP Basic Auth.
   - **Alert Email Gmail (opsional):** isi `SMTP_USER`, `SMTP_APP_PASSWORD` (App Password 16 digit), dan `NOTIFY_EMAIL_TO`.

### Linux / VPS (Dashboard & Paper Trader tanpa MetaTrader 5)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-vps.txt
cp .env.example .env
# Edit .env: set DATA_PROVIDER=twelvedata & TWELVEDATA_API_KEY=...
```

---

## 2. Langkah Menjalankan dari Awal

### Langkah A — (Opsional) Cek MT5 & Refresh Data Historis (Khusus Windows + MT5)
Data Parquet (`data/raw/*.parquet`) dan model terlatih (`models/phase42_*`, `phase4_*`, `phase35_*`, `pb_*`) **sudah tersedia langsung di repository**, sehingga **pengguna Linux tanpa MetaTrader bisa langsung melewati Langkah A** dan langsung ke Langkah B / C / D atau `pytest`.

Untuk memperbarui data historis terbaru dari terminal MT5 Windows:
```powershell
python scripts\check_mt5.py
python scripts\download_data.py
```

### Langkah B — Latih Model Produksi (`Phase 4.2` + `Phase 4` Pembanding)
```powershell
python scripts\train_phase42.py
python scripts\train_phase4.py
```
*(Opsional untuk dropdown model lain di dashboard: `python scripts\train_trend_pullback.py` atau script Phase 3.5.)*

Artifak utama Phase 4.2 akan dibuat di `models/`:
- `models/phase42_bag10_temp_xauusd_h1.joblib`
- `models/phase42_walkforward_report.json`
- `models/phase42_sniper_oos_trades.csv`

### Langkah C — Cek Sinyal Candle H1 Terbaru (CLI)
```powershell
python scripts\generate_signal.py --balance 10000 --risk 1.0
```

### Langkah D — Jalankan Web Dashboard (`http://127.0.0.1:8000`)
```powershell
python scripts\run_dashboard.py
# atau di Windows klik ganda:
start_dashboard.bat
```
Opsi CLI: `--host 0.0.0.0 --port 8000 --no-browser`.

### Langkah E — Jalankan Paper Trader & Alert Email Otomatis
```powershell
# Tes kirim email Gmail SMTP
python scripts\run_paper_trader.py --test-email

# Cek status saldo & trade paper dari SQLite
python scripts\run_paper_trader.py --status

# Jalankan 1 kali evaluasi candle close terbaru
python scripts\run_paper_trader.py

# Jalankan loop terus-menerus setiap pergantian jam H1
python scripts\run_paper_trader.py --loop --balance 10000 --risk 1.0
```

### Langkah F — Jalankan Auto-Trader MetaTrader 5 Lokal (**Khusus Akun DEMO**)
> **Keamanan:** `MT5DemoTrader` menolak keras akun `REAL` (`ACCOUNT_TRADE_MODE_DEMO` check) dan memiliki SQLite idempotency (`data/mt5_demo_orders.db`) agar tidak membuka posisi ganda pada candle yang sama. Pastikan tombol **Algo Trading** di terminal MT5 aktif (`ON`).

```powershell
# 1. Cek status akun MT5 Demo, saldo, posisi terbuka, dan log eksekusi
python scripts\run_mt5_demo_trader.py --status

# 2. Preview rencana order tanpa mengeksekusi (--dry-run)
python scripts\run_mt5_demo_trader.py --dry-run

# 3. Jalankan loop otomatis (contoh: lot tetap 0.01 + filter Non-Asia + SL cap $35)
python scripts\run_mt5_demo_trader.py --loop --fixed-lot 0.01 --non-asia --max-sl-usd 35

# 4. Contoh compound flat risk untuk Akun Cent $100 (10,000 USC) dengan risiko 5%
python scripts\run_mt5_demo_trader.py --loop --fixed-lot 0 --balance 10000 --risk 5 --fixed-risk --non-asia
```

---

## 3. Menjalankan Automated Tests

```powershell
# Windows (dengan package MetaTrader5)
pytest tests -v

# Linux / VPS (tanpa MetaTrader5)
pytest tests -v --ignore=tests/test_mt5_executor.py
```
- **Windows:** `47` test (`no-leakage`, `BaggedTempLightGBMMetaModel`, `dashboard_api`, `d1_sell_guard`, `health_monitor`, `email_notifier`, `live_stream`, `mt5_executor`, `twelvedata_and_auth`).
- **Linux / VPS (tanpa `MetaTrader5`):** jalankan dengan `--ignore=tests/test_mt5_executor.py` (`41` test core, model, API, & `Phase 4.2` lolos tanpa memerlukan terminal Windows MT5).

---

## 4. Deploy Produksi di Linux VPS (`systemd`)

Contoh unit service untuk dashboard & paper trader loop di `/opt/xauusd`:

```ini
# /etc/systemd/system/xauusd-dashboard.service
[Service]
WorkingDirectory=/opt/xauusd
ExecStart=/opt/xauusd/.venv/bin/python scripts/run_dashboard.py --host 0.0.0.0 --port 8000 --no-browser
Restart=always
```

```ini
# /etc/systemd/system/xauusd-paper-trader.service
[Service]
WorkingDirectory=/opt/xauusd
ExecStart=/opt/xauusd/.venv/bin/python scripts/run_paper_trader.py --loop
Restart=always
```

Aktifkan dan pantau log:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now xauusd-dashboard.service xauusd-paper-trader.service
journalctl -u xauusd-paper-trader.service -f
```
