"""
apex_trader.py — Paper-Trading-Engine (Phase B)

Liest apex_signals.json, waehlt taeglich Top-1 BREAKOUT nach Score, eroeffnet
Positionen wenn Trigger (high >= buy_above) erreicht und Cash verfuegbar.
Trailing-Stop: bei high >= Entry*1.08 -> SL springt auf Entry*1.05 (one-shot).
Schreibt apex_positions.json (State) + apex_trade_log.json (Journal).

Mode-Switch via TRADING_MODE env var ("paper"|"live"). Im "live"-Modus
ruft eToro-API auf (Stub, noch nicht implementiert).

USAGE:
    py apex_trader.py                 # einmaliger Run
    py apex_trader.py --reset         # State + Log loeschen, frisch starten
    py apex_trader.py --dry-run       # nichts schreiben, nur loggen
    py apex_trader.py --status        # aktuellen Stand anzeigen

DEPENDENCIES: yfinance, pandas
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from datetime import datetime, date, timedelta, timezone
from pathlib import Path
from collections import defaultdict

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRADING_MODE = os.environ.get("TRADING_MODE", "paper").lower()  # "paper" | "live_dry" | "live"
ETORO_API_KEY  = os.environ.get("ETORO_API_KEY", "")
ETORO_USER_KEY = os.environ.get("ETORO_USER_KEY", "")
ETORO_ENV      = os.environ.get("ETORO_ENV", "demo").lower()   # demo | live
ETORO_ACCOUNT_ID = os.environ.get("ETORO_ACCOUNT_ID", "")   # legacy, nicht mehr genutzt

# Risk parameters
# 2026-06-12: Bumped 300->400, 5->7 fuer Rotation-Test (User-Request).
# Scope: testen ob mehr Slots + Momentum-Filler die Cash-Auslastung verbessern.
CAPITAL_INITIAL = 0.0           # seit 26.12.2026: Kapital = Stand des eToro-Demo-Kontos (apex_etoro_mirror)
POSITION_SIZE   = 50.0          # USD pro Trade, NUR alte Pfade (aus). ApexScan 2: SCAN2_SIZE_PCT
MAX_POSITIONS   = 7             # gleichzeitig offene Positionen
CASH_RESERVE    = 50.0          # Mindest-Cash-Reserve (Puffer)
# 2026-07-15: Sweet-Spot-Band aufs Trader-Pick-Ranking (analog TG_SWEET_BAND in ApexScan,
# schon fuer Telegram live). Vereinheitlicht Trader mit Telegram-Kanal. BREAKOUT im Band
# [90,120) wird bevorzugt, ausserhalb nach Naehe zum Band-Zentrum. 2J-Backtest: WR
# 52.9->54.1%, PF 1.59->1.68, Profit +36pp (Re-Ranking, kein Signal-Loss). Rollback = None.
PICK_BAND = (90.0, 120.0)
# 2026-07-23 Schema B: VCP-first Pick-Prioritaet (der grosse Score-Hebel). VCP-Kandidaten
# (cat_vcp_strength>0 = ATR-Kontraktion) werden VOR dem Band gepickt. 2J-Backtest (faithful
# Live-Band-Key, Sanity: reproduziert echte Picks): WR 54.4->56.8%, PF 1.81->2.03, +57pp,
# VCP-Anteil im Buch 35->46%. VCP>0 = 59% WR vs 49% ohne. Reines Re-Ranking, Signal-Count
# identisch. 4x groesser als Schema A (Score-Bonus). Rollback = False.
VCP_PICK_PRIORITY = True

# === EREIGNIS-FILTER (2026-09-10) — Option C, Schritt 1 ===
# HERKUNFT: Das Edge-Audit vom 06./07.09. hat sechs Muster-Hypothesen getestet und ALLE
# verworfen (movement_class, closing_strength, Score-Baender, >=2-Merkmale, MEAN_REVERSION,
# Leiter/Stagnation). Ueberlebt haben nur ZWEI Merkmale — und beide sind keine Chartmuster,
# sondern EREIGNISSE: `gap_gt_2pct` (+16.7% WR-Lift, CONFIRMED, n=38) und
# `analyst_upside_gt_15pct` (+12.4%, CONFIRMED, n=30). Dasselbe sagen die 309 Postmortems:
# entschieden hat jedes Mal Information (Guidance-Richtung, Abstand zum Bericht), nie ein Muster.
# MESSUNG (Live-Equity-Tracker, 164 Signale mit Upside-Wert, Split 03.07.):
#   Upside>=15 ODER Gap>=2   n=63  WR 57%  Ø +2.74%  PF 2.36   (IS +2.11 / OOS +3.21)
#   weder noch               n=101 WR 46%  Ø +0.46%  PF 1.17
#   Zielerreichung steigt monoton ueber die Upside-Baender: 24.5 / 21.1 / 36.8 / 50.0%
# DREI EHRLICHE VORBEHALTE:
#  1. Nur 4 Monate Daten (Analysten-Felder erst ab 05.05.). Genau die Stichprobengroesse,
#     die im Audit ZWEIMAL getaeuscht hat (stark auf 2 Jahren, tot auf 4).
#  2. NICHT backtestbar: yfinance liefert keine Point-in-Time-Analystenziele, der Backtest
#     hat keine Earnings-/Analysten-Schicht. Die vorab fixierte Latte ("2-Jahres-Backtest,
#     n>=60") ist fuer Ereignis-Merkmale prinzipiell unerreichbar — deshalb Live-Daten mit
#     Out-of-Sample-Split als Ersatz. Das ist ein SCHWAECHERER Nachweis, bewusst so.
#  3. Der Equity-Tracker unterstellt Fills zum Trigger-Preis; die sind nachweislich nicht
#     immer verfuegbar (Entry-Drift-Gate). +2.74% ist damit eher zu hoch als zu niedrig.
# ABBRUCH-KRITERIUM, VORAB FIXIERT (damit es spaeter nicht wegdiskutiert wird):
#   Nach 30 gefilterten Trades: liegt Ø < +1.0% ODER PF < 1.4, wird der Filter abgeschaltet.
#   Zusaetzlich abschalten, wenn >50% der Verwerfungen auf fehlende Analysten-Daten
#   entfallen (dann filtern wir Datenlage statt Qualitaet).
# Rollback: EVENT_FILTER_ENABLED = False.
EVENT_FILTER_ENABLED = True
EVENT_MIN_UPSIDE     = 15.0   # cat_analyst_upside in Prozent
EVENT_MIN_GAP        = 2.0    # cat_gap_pct in Prozent

# Setup-Filter — BREAKOUT only.
# 2026-06-12: STAGE_2 wieder raus. Widerspricht der Rotations-These (Hold 60d,
# blockiert Slot wochenlang). Schnelle ~5%-Spruenge sind das Momentum-Filler-Job.
ALLOWED_SETUPS  = {"BREAKOUT"}

# === APEXSCAN 2 (2026-12-26) — ersetzt die BREAKOUT-Signale als Kaufquelle ===
# Alte BREAKOUTs waren live schlechter als Zufallskaeufe (-0.77% gegen -0.20% je Trade) und
# der Ereignis-Filter hat sein Abbruchkriterium erreicht. Messwerte: SCANNER_V2.md.
# Bestehende BREAKOUT-Positionen laufen nach ihren alten Regeln aus.
# Rollback: LEGACY_SCANNER_ENABLED = True, SCAN2_ENABLED = False.
LEGACY_SCANNER_ENABLED = False
SCAN2_ENABLED          = True
LEGACY_TRADES_ENABLED  = False   # Intraday + Momentum-Filler: aus seit 26.12.2026 (User), PF ~1.0 ohne Kosten
SCAN2_SIZE_PCT         = 0.05    # je Kauf 5 % des Kontostands (User 26.12.2026) ...
SCAN2_MAX_POSITIONS    = 20      # ... bei hoechstens 20 Aktien. Beides wie im 13-Jahres-Test
SCAN2_HOLD_SESSIONS    = 20      # Verkauf kurz vor Schluss des 20. Handelstags (Kauftag = 1)
SCAN2_STOP_PCT         = 0.20    # nur Notbremse: engere Stops kosten im Test Ertrag
SCAN2_MAX_AGE_DAYS     = 4       # Kalendertage; deckt lange Wochenenden ab

# Telegram-aequivalentes Gate (mirrors ApexScan.py)
TG_MIN_RR       = 1.5
TG_MIN_UPSIDE   = 8.0
TG_MIN_SCORE    = {
    # 2026-07-22: BREAKOUT 70->80. Gate-Sweep (160 Live-Outcomes + 169 2J-Backtest, BEIDE
    # bestaetigt): sub-80 = 33-37% WR, Gate 80 hebt WR +2.2pp (Equity) / 54.4->56.2% (Backtest),
    # Profit steigt, 88% Signal-Retention (gedroppte 65% Loser). Peak bei 80, kippt ab 85.
    # SCAN_MIN_SCORE bleibt 70 -> Equity-Tracker misst sub-80 weiter (Verifikation + Protection).
    "BREAKOUT":      80,
    "VCP":           70,
    "SHORT_SQUEEZE": 65,
    "STAGE_2":       60,
    "MEAN_REVERSION": 70,
}
TG_MIN_SCORE_DEFAULT = 70

# Trailing-Stop — Leiter (3 Stufen) statt one-shot
# Phase-1 Update 2026-06-07: ersetzt single-step +8%->+5% durch progressive Stufen
# Fruehstufe 2026-07-31 (trail_sweep.py, 92 Trades auf Tagesbar-Pfaden): unter +6% war
# NICHTS geschuetzt — nur 15% aller Trades erreichten je Step 1, d.h. bei 85% feuerte die
# Ladder nie und sie fielen mit dem Initial-Stop zurueck. 12 Trades liefen >=+3% und endeten
# <=+1% (-30.4pp). Neue Stufe +4% -> +2% gesichert: Sim +12.7pp, WR 46.7->50.0%. Die grossen
# Gewinner blieben unberuehrt (PAY/RHI/HAS/ABBV/NKTR/JBL in JEDER Variante identisch) — ein
# Trailing-Stop feuert nur bei Rueckkehr, wer ueber +4% weiter ausbricht laeuft ungebremst.
# ⚠ REGIME-KONDITIONAL: Sample ist die Baer-/Chop-Phase Jun-Jul 2026. Im Bullenmarkt gibt es
# mehr echte Runner -> Fruehstufe bei BULLISH-Regime neu bewerten (Rollback = diese Zeile raus).
# 2026-08-04 Nachzug (User-Beobachtung an PINS): zwischen +4% und +10% stand der Stop STILL
# (die alte Stufe +6%->+2% war identisch zu Step 1 = wirkungslos). PINS lief auf +5.5% mit einem
# Stop bei +2% = 3.5pp Rueckgabe-Risiko. Zwischenstufen nachgezogen + eigene Stufe bei +8%.
# trail_sweep (95 Trades, Tagesbar-Pfade): -13.1pp -> -6.3pp, WR unveraendert 51.6%, Ø Win
# STEIGT (+3.48% -> +3.62%). Kosten: 2 Stops mehr, LUV gibt 1.3pp ab. Kein weiterer Runner beruehrt.
TRAIL_LADDER = [
    (1.04, 1.02),   # Step 1: high >= +4%  -> SL +2%   gesichert
    (1.06, 1.04),   # Step 2: high >= +6%  -> SL +4%   (war +2% = no-op)
    (1.08, 1.06),   # Step 3: high >= +8%  -> SL +6%   [NEU 04.08.]
    (1.10, 1.07),   # Step 4: high >= +10% -> SL +7%   (war +6%)
    (1.14, 1.11),   # Step 5: high >= +14% -> SL +11%  (war +10%)
]
# Momentum-Trailing (2026-06-23): ausbrechende Momentum-Namen NICHT hart bei +6% cutten,
# sondern laufen lassen. Ab dem alten TP-Level (+6%) Trailing aktivieren + Gewinn sichern.
# Etwas mehr Luft als die generische Ladder (Momentum ist volatiler -> Whipsaw vermeiden).
MOMENTUM_TRAIL_LADDER = [
    (1.04, 1.02),   # Step 1: high >= +4%  -> SL +2%    gesichert  [31.07.]
    (1.06, 1.04),   # Step 2: high >= +6%  -> SL +4%    (war +3.5%) [04.08.]
    (1.08, 1.06),   # Step 3: high >= +8%  -> SL +6%    [NEU 04.08.]
    (1.10, 1.075),  # Step 4: high >= +10% -> SL +7.5%
    (1.15, 1.115),  # Step 5: high >= +15% -> SL +11.5%  (danach Continuous-Trail, s.u.)
]
# Continuous Trail (2026-07-03): NACH Ladder-Step 3 (>+15%) uebernimmt eine Formel
# SL = high * (1 - MOMENTUM_TRAIL_GIVEBACK). Ladder bleibt bis +15% (Struktur/Anti-Whipsaw),
# danach linear mit — kein Cap mehr bei +11.5%. Bei +25% Runner -> +17.5% gesichert;
# +50% -> +41%; +100% -> +88%.
MOMENTUM_TRAIL_GIVEBACK = 0.06   # 6% Give-Back vom High (nach +15%-Ladder-Ende)
# Backward-Compat: alte Felder bleiben, werden aber nicht mehr genutzt
TRAILING_TRIGGER_MULT = 1.08
TRAILING_TARGET_MULT  = 1.05

# === Symmetrische Stop-Pruefung (2026-08-24) ===
# BEFUND: Der TP-Check lief immer gegen das Tages-HIGH (get_today_high, 1-Min-Bars), der
# Stop-Check aber nur gegen `cur` = Close des LETZTEN 1-Min-Bars zum Cron-Zeitpunkt (alle
# 5 Min). Folge: Aufwaertsdochte zaehlten IMMER, Abwaertsdochte nur bei zufaelligem Timing.
# Das ist ein einseitiger Optimismus-Bias von Paper gegenueber einem echten Broker-Stop,
# der auf der Tape ausloest — und ein Kandidat fuer die alte Frage "eToro real -11.7% vs.
# Statistik positiv".
# BELEG LLY 17.08.: Stop 1170.49; zwei 1-Min-Bars schlossen darunter (15:31 -> 1166.12,
# 15:32 -> 1169.71, Tagestief 1163.50). Der Cron sah 15:30 und 15:35 -> kein Exit. Die
# Position lief 3 Tage weiter und schloss mit +2.00% statt -5.18%.
# WICHTIG: Ein Tief zaehlt nur, wenn es NACH dem Setzen des aktuellen Stops lag — sonst
# wuerde eine frisch hochgezogene Trailing-Sprosse sofort von einem Tief ausgeloest, das
# Stunden vorher passierte (dafuer traegt jede Position `stop_set_at`).
# Rollback: False -> exakt das alte reine `cur`-Verhalten.
STOP_CHECK_USE_LOW = True

# === Spiegelfall: HIGH erst ab Einstieg zaehlen (2026-08-24) ===
# get_today_high() liefert das Hoch des GANZEN Tages — auch Bars von VOR unserem Einstieg.
# Das floss in den TP-Check UND in `high_since_entry`, also in die Trailing-Ladder.
# BELEG NWS 06.08.: Einstieg 33.84 um 18:20; Hoch VOR dem Einstieg 35.31, Hoch DANACH nur
# 33.97. high_since_entry wurde 35.31 -> Sprosse 1 -> Stop 34.52, also UEBER dem Einstieg und
# ueber jedem Kurs nach dem Kauf. 15 Min spaeter zu bei +0.21%. Der WULF-Schutz
# (min(new_stop, cur*0.995)) griff nicht, weil NWS duenn handelt und auch `cur` aus einem
# veralteten 1-Min-Bar kam — zwei Datenfehler, die sich gegenseitig gedeckt haben.
# TP-Seite gemessen: KEIN Phantom-Gewinn in 20 TP-Exits, aber ein Beinahe-Fall (SE 12.08.:
# Ziel 130 lag vor dem Einstieg schon bei 131.90; der Kurs kam danach nochmal auf 130.26,
# der Gewinn war also echt). Der Schaden sitzt in der Ladder, nicht im TP — eine Sprosse
# braucht nur +4%, und das tickt am Einstiegstag oft schon vor dem Kauf.
# NICHT betroffen: trigger_pending (dort ist das Tages-High korrekt — die Position existiert
# noch nicht, die Frage ist ja gerade, ob der Trigger heute irgendwann lief).
# Rollback: False -> wieder das ungefensterte Tages-High.
HIGH_CHECK_SINCE_ENTRY = True

# === ENTRY-DRIFT-GATE (2026-08-27) — modus-unabhaengiges Gap-Gate ===
# BEFUND: Das bisherige Gap-Gate sass AUSSCHLIESSLICH im eToro-Zweig (open_position ->
# etoro_open_position -> GapTooLargeError -> Rollback) und verglich den eToro-Ask mit dem
# yfinance-Entry. Seit TRADING_MODE=paper (07.08.) wird etoro_open_position nie aufgerufen,
# also lief das Gate DREI WOCHEN nicht. Beweis: letzter gap-gate-Reject im Log = 06.08. (CLX),
# einen Tag vor der Umstellung; seither 15 Opens, 0 Rejects.
# WARUM DAS TEUER IST: der Trigger feuert auf dem TAGES-High, und
#   entry_actual = max(p["entry"], min(cur_price, p["entry"]*1.005))
# nimmt den Trigger als BODEN und deckelt bei +0.5%. Eroeffnet die Aktie weit ueber dem
# Trigger, buchen wir trotzdem Trigger*1.005 — einen Preis, den es an dem Tag nie gab.
# GEMESSEN (5-Min-Bars gegen jeden open-Event seit 07.08.): 5 von 15 Fills haetten geblockt
# gehoert und tragen +27.3 von +34.2pp = 80% des Ergebnisses. Ohne sie Ø +0.69% statt +2.28%.
#   SE  Trigger 115.77 vs Markt 129.02 (+11.4%) -> "gewann" +11.73%
#   HP  Trigger  36.14 vs Markt  38.99 ( +7.9%) -> "gewann" +10.13%
#   FCX Trigger  71.36 vs Markt  76.07 ( +6.6%) -> "gewann" +10.60%
#   FOXA Trigger 60.35 vs Markt  63.09 ( +4.5%) -> +2.00%
#   SNAP Trigger  5.83 vs Markt   5.38 ( -7.7%) -> -7.20%, gekauft UNTER dem eigenen Stop 5.41
# Beide Richtungen zaehlen, daher abs(): +Drift = Kurs weggelaufen (Chase), -Drift = Ausbruch
# schon gescheitert. Gleiche Schwelle und gleiche Konvention wie das eToro-Gate, das im
# Live-Modus als zweite Linie bestehen bleibt (dort gegen den echten Ask).
# LEHRE: Eine Schutzregel im Zweig eines Betriebsmodus faellt mit diesem Modus lautlos aus.
# Rollback: ENTRY_DRIFT_GATE_ENABLED = False.
ENTRY_DRIFT_GATE_ENABLED = True
ENTRY_DRIFT_GATE_PCT     = 3.0

# === Mindest-Gewinn fuer den EOD-Rescue (2026-08-28) ===
# BEFUND: Ein Breakeven-Stop hat NULL Toleranz. Solange der Stop nur gegen den 5-Min-Snapshot
# geprueft wurde, ueberlebte so eine Position kurze Dochte; seit der Tief-Pruefung (24.08.,
# STOP_CHECK_USE_LOW) reicht ein Ausschlag von Hundertstelprozent.
# LIVE-BILANZ seit dem Stop-Fix — 4 von 4 gruenen Rescues tot, zwei davon in MINUTEN:
#   FIX  26.08. 21:45 (+0.62%) -> 27.08. 15:50  0.00%   (18 h)
#   CACI 26.08. 21:45 (+0.49%) -> 27.08. 15:50  0.00%   (18 h)
#   ASAN 27.08. 21:45 (+0.24%) -> 27.08. 21:50 -0.05%   ( 5 Min!)
#   NOW  28.08. 21:45 (+0.33%) -> 28.08. 21:55  0.00%   (10 Min!)
# ASAN und NOW starben, BEVOR der Handelstag zu Ende war: der Pfad wandelt ausdruecklich in
# eine UEBERNACHT-Position um, und die naechsten Laeufe derselben Sitzung stoppen sie sofort
# wieder aus. Der Mechanismus widersprach seiner eigenen Absicht.
# Die 4 Faelle haetten als EOD-Close +1.68pp gebracht statt -0.05pp.
# STUDIE (scratchpad/rescue_stop_study.py, alle 21 gruenen Rescues, 5-Min-Replay unter der
# AKTUELLEN Stop-Mechanik): Breakeven Ø +0.57% | Ur-Stop -3% Ø +0.60% | kein Rescue Ø +0.93%
# (WR 85.7%, 18 von 21 Trades dafuer). Der Breakeven-Wert ist dabei noch zu HOCH gemessen,
# weil er ueberwiegend aus der Zeit mit Snapshot-Toleranz stammt.
# ENTSCHEIDUNG (User, 28.08.): Variante (a) — nur die hauchduennen nicht mehr retten, statt
# den Rescue ganz abzuschaffen. Das haelt die Juni-Entscheidung "kein hartes Banken am EOD"
# fuer starke Schluesse intakt und deckt trotzdem alle vier beobachteten Schadensfaelle ab
# (alle lagen unter +1%). Begruendung mechanisch: ein Breakeven-Stop auf +0.4% ist kein Stop,
# sondern ein verzoegerter Verkauf mit Uebernacht-Gap-Risiko.
# Rollback: 0.0 -> exakt das alte Verhalten (die Bedingung wird dann nie wahr).
RESCUE_MIN_PNL_PCT = 1.0

# Stagnations-Exit — totes Kapital freigeben fuer neue Signale
# Phase-1 Update 2026-06-07
STAGNATION_DAYS    = 5      # nach 5 Tagen
STAGNATION_PNL_MIN = -2.0   # PnL zwischen -2 %
STAGNATION_PNL_MAX = 2.0    # und +2 % -> close

# Replacement-Logik — wenn alle Slots voll und neues Signal qualifiziert
# Phase-1 Update 2026-06-07
REPLACEMENT_MIN_SCORE       = 90.0   # neues Signal muss Elite-Bucket sein
REPLACEMENT_WEAKEST_MIN_PNL = 2.0    # schwaechste Position muss >= +2 % im Plus sein
                                     # (niemals Verlust realisieren fuer Replacement)
# Catalyst-Requirement: Pocket Pivot ODER Gap >= 2 % (CONFIRMED/HYPOTHESIS Positiv-Lift)

# Trigger-Window: Signal expired wenn nach N Tagen nicht getriggert
#  Mirrors apex_equity.py + apex_backtest_v2.py (= 3-day cap, matched 61.8 % BO-WR Messung).
#  Re-Validation (Ticker in heutiger Scan) refresht signal_date.
MAX_TRIGGER_DAYS = 3

# Close-Cooldown (2026-06-22 Bugfix): ein gerade geschlossener Ticker darf N Tage NICHT
# re-geoeffnet werden. Verhindert die Duplicate-Trap (BACKLOG #8) als realen Churn:
# ASML wurde an 5 Daten emittiert; nach Stagnation-Close der 15.6-Version oeffnete die
# 19.6-Version 5 Min spaeter am alten buy_above ($1942) ueber dem Marktkurs.
CLOSE_COOLDOWN_DAYS = 5

# Hold-Window: Time-Exit pro Setup (matched apex_equity.py horizon_to_days)
HOLD_DAYS_PER_SETUP = {
    # 2026-07-29 21->30: Haltedauer-Sweep (2J-Backtest, sauber backtestbar): 30d ist das
    # Optimum (+60pp/2J vs 15d, +28pp vs 21d), robust in BEIDEN Regimes (Bull +45pp, Baer +15pp),
    # WR-Kosten ~2pp, PF stabil. Slow-Winner (24% Time-Exits, 79% positiv, 70-96% des Wegs zum TP)
    # erreichen ihren TP. Vereinheitlicht mit Equity/Backtest (behebt 15-vs-21-Diskrepanz #7).
    "BREAKOUT":       30,
    "VCP":            40,
    "STAGE_2":        60,
    "SHORT_SQUEEZE":  20,
    "MEAN_REVERSION": 20,
    "REVERSAL":       40,
    "MOMENTUM":        7,   # Filler: schneller Sprung, schnell wieder raus
    "INTRADAY":        1,   # Intraday-Catcher: same-day raus (EOD-Hardclose greift eh frueher)
}
HOLD_DAYS_DEFAULT = 21


def hold_days_for(setup: str) -> int:
    return HOLD_DAYS_PER_SETUP.get(setup, HOLD_DAYS_DEFAULT)


def trading_days_held(opened_iso: str) -> int:
    """Anzahl Handelstage (Mo-Fr) seit Eroeffnung — fuer Stagnation-Exit.
    Fix 2026-06-23: vorher zaehlte der Stagnation-Check Kalendertage inkl. Wochenende,
    d.h. ein Fr-eroeffneter Trade war Mi schon 'Tag 5'. Feiertage NICHT ausgenommen
    (selten, verzoegert Exit max. 1 Tag = konservativ, haelt eher laenger)."""
    try:
        import numpy as np
        opened = datetime.fromisoformat(opened_iso.replace("Z", "+00:00")).date()
        today = datetime.now(timezone.utc).date()
        return int(np.busday_count(opened, today))
    except Exception:
        return 0


def recently_closed_tickers(state: dict, days: int = CLOSE_COOLDOWN_DAYS) -> set:
    """Tickers die in den letzten `days` Tagen geschlossen wurden — NICHT sofort re-entern.
    Fix fuer Duplicate-Trap: Ticker an mehreren Daten emittiert -> nach Close re-Open."""
    out = set()
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    for p in state.get("closed", []):
        try:
            ca = datetime.fromisoformat(str(p.get("closed_at", "")).replace("Z", "+00:00"))
            if ca >= cutoff:
                out.add(p.get("ticker"))
        except Exception:
            continue
    return out

# Pfade
SCRIPT_DIR = Path(__file__).resolve().parent
SIGNALS_FILE   = SCRIPT_DIR / "apex_signals.json"
POSITIONS_FILE = SCRIPT_DIR / "apex_positions.json"
MARKET_FILE    = SCRIPT_DIR / "apex_market.json"
TRADE_LOG_FILE = SCRIPT_DIR / "apex_trade_log.json"
ETORO_LOG_FILE = SCRIPT_DIR / "apex_etoro_events.json"   # separater Stream (2026-07-06)
OVERRIDES_FILE = SCRIPT_DIR / "apex_manual_overrides.json"   # Phase 2: User/Claude-Overrides
MOMENTUM_CACHE = SCRIPT_DIR / "apex_momentum_cache.json"     # Momentum-Filler (Tages-Cache)
SCAN2_FILE     = SCRIPT_DIR / "apex_scan2_state.json"         # Signale von apex_scan2.py
US_TICKERS     = SCRIPT_DIR / "us_tickers.txt"

# Momentum-Filler (2026-06-12) — fuellt Slots wenn Scanner-Signale nicht reichen
MOMENTUM_UNIVERSE_SIZE     = 200    # Top-N tickers aus us_tickers.txt
MOMENTUM_CACHE_MAX_AGE_H   = 6      # cache max 6h alt, dann refresh
MOMENTUM_PERF_5D_MIN       = 3.0    # mind. +3 % in 5 Handelstagen
MOMENTUM_RSI_MAX           = 72     # nicht ueberkauft
MOMENTUM_VOL_RATIO_MIN     = 1.2    # mind. 20 % ueber 20d-Durchschnitt
MOMENTUM_PRICE_MIN         = 5.0    # keine Penny-Stocks
MOMENTUM_MIN_SCORE         = 60     # eigene Score-Scale, NICHT mit Scanner vergleichbar
MOMENTUM_TP_PCT            = 0.06   # +6 % Target (User-These: schnelle 5%-Spruenge)
MOMENTUM_SL_PCT            = 0.04   # -4 % Stop
MOMENTUM_ENTRY_BUFFER      = 0.005  # buy_above = current * 1.005 (Trigger ueber jetzigem Kurs)
# 2026-07-22 Above-VWAP-Gate fuer EOD->SWING-Rescue. Befund (n=18 closed): der Rescue ist
# netto -1.01pp (13/18 schaden) — Intradays konvertieren ~breakeven und bluten als Swing zum
# -4%-Stop. Gate: nur noch rescuen wenn die Position bei EOD UEBER VWAP schliesst (Staerke-
# Signal). Unter VWAP = flacher Bleeder -> stattdessen bei EOD schliessen (kleiner Gewinn/Verlust
# festhalten statt ausbluten). Fail-open: bei Fetch-Fehler (VWAP unbekannt) wird gerescued wie
# bisher. Exit-Mechanik = backtest-blind (#24), daher Rollback-Flag. Rollback = False.
RESCUE_REQUIRE_ABOVE_VWAP  = True
# 2026-08-20 (BACKLOG #16 geloest): Rescue NUR noch fuer gruene Positionen. Der rote Zweig
# ("-4% Raum zum Erholen") kostete ueber 13 Trades -30.00%, waehrend der gruene Zweig (n=20,
# Breakeven-Stop) +29.28% verdiente — zusammen ergab das die dokumentierten -1.01pp.
# Rollback = Flag auf False (dann greift wieder der -4%-Zweig).
RESCUE_REQUIRE_GREEN       = True
# 2026-07-29: Self-Healing SL-Reconcile in sync_etoro_positions — gleicht eToros SL jeden Run
# mit dem Paper-Stop ab, re-pusht bei Drift >0.3%. Absicherung gegen stille Trailing-Push-
# Fehler (der update_sl_tp-404-Bug lief wochenlang unbemerkt). Rollback = False.
SL_RECONCILE_ENABLED = True

# ---------------------------------------------------------------------------
# Intraday-Momentum-Catcher (2026-06-18) — EXPERIMENT, opt-in via env-flag.
# User-These: Aktien die JETZT intraday laufen catchen, 5% mitnehmen, same-day raus.
# Bewusst risikoreich (MOMO-Profil, BACKLOG #2). Sauber instrumentiert + rollback-bar.
# Reaktiviert/scant NUR die bereits gefilterten Daily-Momentum-Kandidaten (leichter Fetch).
# ---------------------------------------------------------------------------
INTRADAY_ENABLED       = os.environ.get("INTRADAY_ENABLED", "0").strip() in ("1", "true", "True", "yes")
# Option B (2026-06-19): Slot-Split. Swing (BREAKOUT+Momentum) max 4, Intraday reserviert 3.
# 2026-07-10 Ausbau: Intraday ist bester EV (WR 62%, +1.73%/Trade). Reserved 2->3, Max 2->4.
# Intraday darf in Swing-Slots wachsen wenn diese frei sind; Reservierung schuetzt nur Untergrenze.
INTRADAY_RESERVED_SLOTS = 3       # fix fuer Intraday reservierte Slots (2->3)
SWING_MAX_POSITIONS     = MAX_POSITIONS - INTRADAY_RESERVED_SLOTS   # = 4 fuer Scanner+Momentum
INTRADAY_MAX_POSITIONS = 4        # max gleichzeitige Intraday-Plays (2->4)
INTRADAY_GAIN_MIN      = 1.0     # min % vom Tages-Open (schon in Bewegung) — 1.5->1.0
INTRADAY_GAIN_MAX      = 6.0     # max % vom Open (nicht schon erschoepft/zu spaet)
INTRADAY_TP_PCT        = 0.05    # +5 % Target (User-Ziel)
INTRADAY_SL_PCT        = 0.03    # -3 % Stop (intraday dreht schnell -> eng)
INTRADAY_PRICE_MIN     = 5.0     # keine Penny-Stocks
INTRADAY_RANGE_POS_MIN = 0.55    # last muss im oberen Teil der Tagesspanne sein (Momentum intakt)
# 2026-07-10 Anti-Peak-Chase (Ansatz B): 5 Filter gegen "im Hoch kaufen".
INTRADAY_RANGE_POS_MAX = 0.90    # NICHT am absoluten Top (>0.90 = parabolisch, mean-revert-Gefahr)
INTRADAY_VOL_RATIO_MIN = 1.3     # heute-Vol vs. Vortage-Schnitt (Bestaetigung, kein toter Move)
INTRADAY_VOL_RATIO_MAX = 5.0     # >5x = Blow-off/Panik-Bid, meist Distribution
INTRADAY_CONSOL_BARS   = 3       # letzte N 5m-Bars: kein neues High im letzten Bar (= Pause statt FOMO)
INTRADAY_MIN_ET_HOUR   = 10      # kein Entry vor 10:00 ET (Open-Volatility ist Falle)
INTRADAY_GAP_MAX_PCT   = 3.0     # Open vs Vortag-Close: >3% Gap = News-Spike, nicht reine Intraday-Kraft
# 2026-12-26: auf New Yorker Zeit umgestellt. Vorher feste UTC-Zeiten (19:45/19:15) — die galten nur
# im Sommer; im Winter schloss der Trader dadurch 75 statt 15 Min vor US-Boersenschluss.
INTRADAY_EOD_NY        = "15:45" # Hard-Close ab dieser NY-Zeit (15 Min vor US-Close 16:00)
# 2026-07-15 (EQNR-Fall): kein NEUER Intraday-Entry mehr ab dieser Zeit. EQNR wurde
# 19:36 UTC geoeffnet (9 Min vor EOD-Cutoff) -> sofort EOD-konvertiert, bei BE gestorben.
# Ein Intraday-Play braucht Zeit zum Arbeiten; 30 Min Restlaufzeit reichen nicht.
INTRADAY_ENTRY_CUTOFF_NY = "15:15"
INTRADAY_CACHE         = SCRIPT_DIR / "apex_intraday_cache.json"
# 2026-07-16: Reject-Log — welche Intraday-Kandidaten wurden von welchem Filter geblockt?
# Tages-dedupliziert (letzte Beobachtung pro Ticker/Tag), 14d-Retention. Auswertung in
# 2-3 Wochen: was wurde aus den Abgelehnten (RHI/MAT-Frage: sperren wir die Staerksten aus)?
# MUSS in run_trader.sh in die git-add-Liste, sonst bleibt es auf der VM.
INTRADAY_REJECTS_FILE  = SCRIPT_DIR / "apex_intraday_rejects.json"
INTRADAY_REJECTS_KEEP_DAYS = 14

# --- 2026-07-17: EU-Takt-Guard (Grundsatzentscheid "messen statt bauen") -----------
# EU-Boersen (Xetra/Paris/Amsterdam/London/...) schliessen 15:30 UTC, unser Trader-Cron
# laeuft 13:00-21:00 UTC -> nur 2.5h echte Ueberlappung. Nach EU-Close liefert yfinance
# den Close-Bar unveraendert weiter, ohne ihn als stale zu markieren: ein Entry um 18:00
# UTC handelte auf 2.5h alten Daten, ein Stop-Check ebenso. Nie passiert (0 EU-Positionen
# seit Tag 1), aber strukturell real und nur durch Zufall folgenlos.
# Entscheid: EU bleibt im SCANNER (der Equity-Tracker simuliert Signale auf Daily-Bars,
# voellig unabhaengig vom Live-Takt = sauberer Edge-Nachweis ohne Timing-Risiko und ohne
# Geld). LIVE gehandelt wird EU nur, wenn die EU-Boerse wirklich offen ist.
# Auswertung bei n>=30 EU-Equity-Trades -> BACKLOG #23.
EU_GUARD_ENABLED    = True      # Rollback = False
EU_SUFFIXES         = {"DE", "PA", "AS", "SW", "L", "MC", "MI"}  # sync: ApexScan.EXCHANGE_SUFFIXES
EU_MARKET_OPEN_UTC  = "07:00"
EU_ENTRY_CUTOFF_UTC = "15:15"   # 15 Min Puffer vor EU-Close (15:30 UTC)
# EU raus aus dem INTRADAY-Universum: dort ist der Takt-Konflikt am schaerfsten. Nach
# 15:30 UTC sind die 5m-Bars eingefroren -> der Vorfilter liest den KOMPLETTEN EU-Tag als
# "gain_from_open", das Time-Gate (et_hour>=10) winkt die letzte EU-Bar durch und wir
# kaufen den Peak eines toten Charts. Rollback = True.
INTRADAY_EU_ENABLED = False


# ---------------------------------------------------------------------------
# Utils
# ---------------------------------------------------------------------------
def log(msg: str):
    print(f"[Trader] {msg}", flush=True)


def f(val, default=0.0):
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def now_iso() -> str:
    """Returns UTC timestamp with explicit Z suffix (unambiguous for any TZ display)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def today_date() -> date:
    return date.today()


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as e:
        log(f"WARN: cannot read {path.name}: {e}")
        return default


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str, ensure_ascii=False)


# ---------------------------------------------------------------------------
# State init / I/O
# ---------------------------------------------------------------------------
def init_state() -> dict:
    return {
        "mode": TRADING_MODE,
        "capital_initial": CAPITAL_INITIAL,
        "cash": CAPITAL_INITIAL,
        "last_updated": now_iso(),
        "pending": [],   # signals seen, not yet triggered
        "open":    [],   # active positions
        "closed":  [],   # closed positions (history)
        "expired": [],   # signals that expired without trigger
        "stats": {
            "total_trades":    0,
            "open_trades":     0,
            "wins":            0,
            "losses":          0,
            "pnl_realized":    0.0,
            "pnl_unrealized":  0.0,
            "equity":          CAPITAL_INITIAL,
        },
    }


def load_state() -> dict:
    state = load_json(POSITIONS_FILE)
    if not state:
        return init_state()
    # Fill any new fields for forward compat
    for k, v in init_state().items():
        if k not in state:
            state[k] = v
    return state


def load_trade_log() -> list:
    return load_json(TRADE_LOG_FILE, default=[]) or []


def append_log(entries: list):
    log_data = load_trade_log()
    log_data.extend(entries)
    save_json(TRADE_LOG_FILE, log_data)


# ---------------------------------------------------------------------------
# Price feed (yfinance)
# ---------------------------------------------------------------------------
def _extract_series(df, ticker, single_ticker, col):
    """Holt eine Spalten-Series aus yfinance-DataFrame, robust gegen MultiIndex."""
    if df is None or df.empty:
        return None
    try:
        if single_ticker:
            # Single-Ticker: flat columns -> df[col]
            if col in df.columns:
                return df[col].dropna()
            return None
        # Multi-Ticker: MultiIndex ('Close', 'ADI') oder ('ADI', 'Close')
        if hasattr(df.columns, "levels"):
            if col in df.columns.get_level_values(0):
                return df[col][ticker].dropna() if ticker in df[col].columns else None
            if ticker in df.columns.get_level_values(0):
                return df[ticker][col].dropna() if col in df[ticker].columns else None
        return None
    except Exception:
        return None


def _yahoo_chart_api(ticker: str, interval: str = "1m", range_: str = "1d"):
    """Yahoo v8 chart endpoint - direkter HTTP-Fetch. Robuster als yfinance bei Throttle."""
    import urllib.request, json as _json
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
           f"?interval={interval}&range={range_}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as r:
        data = _json.loads(r.read().decode("utf-8"))
    res = data["chart"]["result"][0]
    meta = res.get("meta", {})
    return meta, res.get("indicators", {}).get("quote", [{}])[0]


def batch_prices(tickers: list[str]) -> dict[str, float]:
    """Return latest available price per ticker. Empty dict on failure."""
    if not tickers:
        return {}
    try:
        import yfinance as yf
    except ImportError:
        log("yfinance not installed; cannot fetch prices")
        return {}

    result: dict[str, float] = {}
    single = (len(tickers) == 1)

    # 1. yfinance 1m intraday
    try:
        df = yf.download(
            tickers if not single else tickers[0],
            period="2d", interval="1m",
            progress=False, threads=False, auto_adjust=True,
        )
        for t in tickers:
            s = _extract_series(df, t, single, "Close")
            if s is not None and len(s):
                result[t] = float(s.iloc[-1])
        if result:
            log(f"prices: 1m yfinance OK ({len(result)}/{len(tickers)})")
    except Exception as e:
        log(f"1m yfinance failed: {e}")

    # 2. yfinance 5m fallback
    missing = [t for t in tickers if t not in result]
    if missing:
        try:
            m_single = (len(missing) == 1)
            df = yf.download(
                missing if not m_single else missing[0],
                period="2d", interval="5m",
                progress=False, threads=False, auto_adjust=True,
            )
            for t in missing:
                s = _extract_series(df, t, m_single, "Close")
                if s is not None and len(s):
                    result[t] = float(s.iloc[-1])
            log(f"prices: 5m fallback ({len(result)}/{len(tickers)})")
        except Exception as e:
            log(f"5m yfinance failed: {e}")

    # 3. Yahoo v8 chart API direkt (robusteste Methode)
    missing = [t for t in tickers if t not in result]
    if missing:
        log(f"prices: trying v8 chart API for {missing}")
        for t in missing:
            try:
                meta, _ = _yahoo_chart_api(t, "1m", "1d")
                px = meta.get("regularMarketPrice")
                if px:
                    result[t] = float(px)
                    log(f"  v8 chart OK: {t} = ${px}")
            except Exception as e:
                log(f"  v8 chart failed {t}: {e}")

    # 4. Daily-Close als letzte Notbremse
    missing = [t for t in tickers if t not in result]
    if missing:
        try:
            m_single = (len(missing) == 1)
            df = yf.download(
                missing if not m_single else missing[0],
                period="5d", interval="1d",
                progress=False, threads=False, auto_adjust=True,
            )
            for t in missing:
                s = _extract_series(df, t, m_single, "Close")
                if s is not None and len(s):
                    result[t] = float(s.iloc[-1])
                    log(f"  daily fallback: {t}")
        except Exception as e:
            log(f"daily fallback failed: {e}")

    if not result:
        log(f"WARN: NO price for any ticker {tickers}")
    return result


def get_today_high(tickers: list[str]) -> dict[str, float]:
    """Return today's intraday HIGH per ticker (for trigger check on intraday-runs)."""
    if not tickers:
        return {}
    result = {}
    try:
        import yfinance as yf
        single = (len(tickers) == 1)
        df = yf.download(
            tickers if not single else tickers[0],
            period="1d", interval="1m",
            progress=False, threads=False, auto_adjust=True,
        )
        for t in tickers:
            s = _extract_series(df, t, single, "High")
            # Gleiches Squeeze wie in get_today_lows: bei Einzelticker kommt je nach
            # Version ein 1-Spalten-DataFrame. float(df.max()) lief bisher nur ueber
            # einen pandas-Deprecation-Pfad und wird kuenftig ein TypeError.
            if s is not None and getattr(s, "ndim", 1) == 2:
                s = s.iloc[:, 0] if s.shape[1] else None
            if s is not None and len(s):
                result[t] = float(s.max())
    except Exception as e:
        log(f"high yfinance failed: {e}")
    # Fallback v8 chart API
    missing = [t for t in tickers if t not in result]
    for t in missing:
        try:
            meta, quote = _yahoo_chart_api(t, "1m", "1d")
            highs = [h for h in (quote.get("high") or []) if h is not None]
            if highs:
                result[t] = float(max(highs))
            elif meta.get("regularMarketDayHigh"):
                result[t] = float(meta["regularMarketDayHigh"])
        except Exception as e:
            log(f"  high v8 fail {t}: {e}")
    return result


def get_today_hl(tickers: list[str]) -> tuple[dict, dict]:
    """Heutige 1-Min-HIGH- und -LOW-Serien je Ticker, MIT Zeitachse, aus EINEM Download.

    Beide Seiten brauchen die Zeitachse, weil ein Extremwert nur zaehlt, wenn er im richtigen
    Fenster lag: das Tief NACH dem Setzen des Stops (`stop_set_at`), das Hoch NACH dem
    Einstieg (`opened_at`). get_today_high() verdichtet dagegen sofort zum Tagesmaximum und
    wirft damit genau die Information weg, auf die es ankommt.

    Kein v8-Fallback: wo keine Serie ankommt, faellt der Aufrufer auf den alten Pfad zurueck
    (Stop nur gegen cur, High aus get_today_high). Das ist in beide Richtungen die
    konservative Wahl.
    """
    if not tickers:
        return {}, {}
    highs, lows = {}, {}
    try:
        import yfinance as yf
        single = (len(tickers) == 1)
        df = yf.download(
            tickers if not single else tickers[0],
            period="1d", interval="1m",
            progress=False, threads=False, auto_adjust=True,
        )
        for t in tickers:
            for col, sink in (("High", highs), ("Low", lows)):
                s = _extract_series(df, t, single, col)
                # _extract_series liefert im Single-Ticker-Fall je nach yfinance/pandas-
                # Version einen DataFrame mit einer Spalte statt einer Series (MultiIndex-
                # Columns auch bei nur einem Ticker). Ohne Squeeze bricht die Filterung.
                if s is not None and getattr(s, "ndim", 1) == 2:
                    s = s.iloc[:, 0] if s.shape[1] else None
                if s is not None and len(s):
                    sink[t] = s
    except Exception as e:
        log(f"intraday H/L yfinance failed: {e}")
    if len(lows) < len(tickers):
        miss = [t for t in tickers if t not in lows]
        log(f"  intraday-Serien fehlen fuer {miss} — dort alter Pfad (Stop nur auf cur)")
    return highs, lows


def _extreme_since(ser, since_iso, how: str):
    """Tiefster bzw. hoechster 1-Min-Kurs seit `since_iso`.

    Gibt None zurueck, wenn keine Serie da ist ODER keine Bar nach dem Zeitpunkt liegt.
    None heisst ausdruecklich "keine Aussage moeglich" — der Aufrufer muss selbst
    entscheiden, was dann gilt, und darf None nie als Extremwert missverstehen.
    """
    if ser is None or not len(ser):
        return None
    try:
        s = ser
        if since_iso:
            since = datetime.fromisoformat(since_iso.replace("Z", "+00:00"))
            idx = s.index
            if getattr(idx, "tz", None) is None:
                idx = idx.tz_localize("UTC")
            s = s[idx >= since]
        if not len(s):
            return None
        return float(s.min() if how == "min" else s.max())
    except Exception:
        return None


def _low_since(low_ser, since_iso=None):
    """Tiefster Kurs seit `since_iso` — fuer den Stop (Fenster ab stop_set_at)."""
    return _extreme_since(low_ser, since_iso, "min")


def _high_since(high_ser, since_iso=None):
    """Hoechster Kurs seit `since_iso` — fuer TP und Trailing (Fenster ab opened_at)."""
    return _extreme_since(high_ser, since_iso, "max")


def market_open_today() -> bool:
    """True wenn die US-Boerse HEUTE handelt (frische Bars vorhanden).
    Schuetzt vor Trigger/Entry an Feiertagen+Wochenenden (Cron kennt keine Feiertage).
    Check: neuestes verfuegbares SPY-Tagesbar-Datum == heutiges US-Datum (ET ~UTC-4/5)."""
    try:
        import yfinance as yf
        df = yf.download("SPY", period="5d", interval="1d",
                         progress=False, threads=False, auto_adjust=True)
        if df is None or df.empty:
            return True   # im Zweifel offen lassen (Fail-open: nicht handeln blockieren bei Datenfehler)
        last_bar = df.index[-1]
        last_date = last_bar.date() if hasattr(last_bar, "date") else last_bar
        # US-Ostküste grob: UTC-4 (EDT). Feiertags-Erkennung braucht nur Tagesgenauigkeit.
        et_today = (datetime.now(timezone.utc) - timedelta(hours=4)).date()
        is_open = (last_date == et_today)
        if not is_open:
            log(f"market: letztes Bar {last_date} != heute {et_today} -> Boerse zu (Feiertag/WE)")
        return is_open
    except Exception as e:
        log(f"market_open_today check failed ({e}) -> fail-open")
        return True


def market_is_open_now() -> bool:
    """True NUR waehrend echter NYSE-Handelszeit (9:30-16:00 ET) — nicht nur Handelstag.
    KRITISCH fuer Live (2026-06-26): der Cron laeuft ab ~13:00 UTC (= 9:00 ET, 30min VOR
    Open). market_open_today() allein (Tag-Level) hat dann schon einen 'heute'-SPY-Bar und
    feuerte Entries PRE-MARKET (real beobachtet: 10 Opens um 13:15 UTC = 9:15 ET, 15min vor
    Open). Day-Level (Feiertage/WE): market_open_today(). Hour-Level: ET 9:30-16:00 via
    zoneinfo (DST-sicher; Fallback EDT-Annahme UTC-4)."""
    if not market_open_today():
        return False
    try:
        from zoneinfo import ZoneInfo
        et = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        et = datetime.now(timezone.utc) - timedelta(hours=4)   # EDT-Fallback (Sommer korrekt)
    if et.weekday() >= 5:
        return False
    mins = et.hour * 60 + et.minute
    open_now = (9 * 60 + 30) <= mins < (16 * 60)
    if not open_now:
        log(f"market: ET {et.strftime('%H:%M')} ausserhalb 09:30-16:00 -> Entries GESPERRT (pre/post-market)")
    return open_now


# ---------------------------------------------------------------------------
# Telegram-aequivalentes Gate
# ---------------------------------------------------------------------------
def passes_tg_gate(sig: dict) -> bool:
    setup = sig.get("setup", "")
    if setup not in ALLOWED_SETUPS:
        return False
    min_score = TG_MIN_SCORE.get(setup, TG_MIN_SCORE_DEFAULT)
    return (
        f(sig.get("score"))      >= min_score and
        f(sig.get("rr"))         >= TG_MIN_RR and
        f(sig.get("upside_pct")) >= TG_MIN_UPSIDE
    )


# ---------------------------------------------------------------------------
# Momentum-Filler (2026-06-12) — fuellt Slots wenn Scanner-Signale nicht reichen
# Tages-Cache: yfinance Bulk-Download max 1× pro Run-Set, nicht jeden 15-Min-Run.
# ---------------------------------------------------------------------------
def _wilder_rsi(close_series, period: int = 14) -> float:
    """RSI(14) am letzten Punkt. Returns None bei zu wenig Daten."""
    if len(close_series) < period + 1:
        return None
    delta = close_series.diff().dropna()
    up = delta.clip(lower=0)
    dn = (-delta).clip(lower=0)
    avg_up = up.rolling(period).mean()
    avg_dn = dn.rolling(period).mean()
    if avg_dn.iloc[-1] == 0:
        return 100.0
    rs = avg_up.iloc[-1] / avg_dn.iloc[-1]
    return float(100 - (100 / (1 + rs)))


def fetch_trending_universe(limit: int = 25) -> list:
    """yfinance Trending-Quelle: day_gainers + most_actives = Namen die JETZT laufen.
    2026-06-22 (User-Wunsch): zweite Momentum-Quelle, damit der Filler bei duennem
    statischem Universe trotzdem 'in-motion'-Kandidaten findet. KEIN Filter-Loosen —
    diese Namen durchlaufen dieselben Momentum-Filter wie die Top-200."""
    try:
        import yfinance as yf
    except ImportError:
        return []
    if not hasattr(yf, "screen"):
        return []
    syms = set()
    for q in ("day_gainers", "most_actives"):
        try:
            r = yf.screen(q, count=limit)
            for x in (r.get("quotes", []) if isinstance(r, dict) else []):
                s = (x.get("symbol") or "").upper()
                # nur saubere US-Equity-Symbole (keine ^Index/=F-Futures/.Ausland/-Crypto)
                if s and s.isalpha() and 1 <= len(s) <= 5:
                    syms.add(s)
        except Exception as e:
            log(f"trending {q} fail: {str(e)[:80]}")
    log(f"trending: {len(syms)} laufende Namen (day_gainers+most_actives)")
    return list(syms)


_SECTOR_CACHE = None

def _sector_for(ticker: str) -> str:
    """2026-07-11 AP3: Sektor-Lookup fuer Filler/Intraday-Kandidaten (vorher hardcoded
    "Unknown" -> 56% des Paper-Buchs war sektorblind). Quelle: sector_cache.json
    (Scanner-gepflegt). Miss -> yfinance .info einmalig, nur in-memory (Cache-File
    schreibt weiterhin NUR der Scanner — kein Git-Konflikt-Risiko vom VM-Cron)."""
    global _SECTOR_CACHE
    if _SECTOR_CACHE is None:
        _SECTOR_CACHE = load_json(SCRIPT_DIR / "sector_cache.json") or {}
    sec = _SECTOR_CACHE.get(ticker)
    if sec:
        return sec
    try:
        import yfinance as yf
        sec = yf.Ticker(ticker).info.get("sector")
        if sec:
            _SECTOR_CACHE[ticker] = sec   # in-memory fuer diesen Run
            return sec
    except Exception:
        pass
    return "Unknown"


def fetch_momentum_universe() -> list:
    """Holt Top-N US-Tickers + yfinance-Trending, computed Momentum-Filter + Score, cached.
    Returns liste von candidate-dicts (kompatibel zur pending-Struktur)."""
    if not US_TICKERS.exists():
        log("momentum: us_tickers.txt fehlt, skip")
        return []
    with open(US_TICKERS, "r", encoding="utf-8") as fh:
        tickers = [t.strip().upper() for t in fh if t.strip()][:MOMENTUM_UNIVERSE_SIZE]
    # Zweite Quelle: yfinance-Trending (day_gainers/most_actives) dazu mergen
    trending = fetch_trending_universe()
    tickers = list(dict.fromkeys(tickers + trending))   # dedup, Reihenfolge erhalten
    if not tickers:
        return []

    try:
        import yfinance as yf
    except ImportError:
        return []

    log(f"momentum: fetching {len(tickers)} tickers (1mo daily)...")
    try:
        df = yf.download(
            tickers, period="1mo", interval="1d",
            progress=False, threads=True, auto_adjust=True,
            group_by="ticker",
        )
    except Exception as e:
        log(f"momentum: yfinance fail {e}")
        return []

    today = today_date().isoformat()
    candidates = []
    for t in tickers:
        try:
            if len(tickers) == 1:
                tdf = df
            elif hasattr(df.columns, "levels"):
                if t not in df.columns.get_level_values(0):
                    continue
                tdf = df[t]
            else:
                continue
            close = tdf["Close"].dropna()
            vol = tdf["Volume"].dropna()
            if len(close) < 20 or len(vol) < 20:
                continue

            cur = float(close.iloc[-1])
            if cur < MOMENTUM_PRICE_MIN:
                continue

            perf_5d  = (cur / float(close.iloc[-5]) - 1) * 100
            perf_20d = (cur / float(close.iloc[-20]) - 1) * 100
            vol_5  = float(vol.iloc[-5:].mean())
            vol_20 = float(vol.iloc[-20:].mean())
            vol_ratio = vol_5 / vol_20 if vol_20 > 0 else 0
            rsi = _wilder_rsi(close, 14)

            # Filter
            if rsi is None: continue
            if perf_5d < MOMENTUM_PERF_5D_MIN: continue
            if rsi > MOMENTUM_RSI_MAX: continue
            if vol_ratio < MOMENTUM_VOL_RATIO_MIN: continue

            # Momentum-Score (eigene Skala, NICHT mit Scanner vergleichbar)
            #   perf_5d: max +48 (bei 12 % capped)
            #   perf_20d positive: max +15
            #   vol_ratio: max +18
            #   RSI sweet 50-65: +10
            score = (
                min(perf_5d, 12) * 4 +
                min(max(perf_20d, 0), 30) * 0.5 +
                min(vol_ratio, 3.0) * 6 +
                (10 if 50 <= rsi <= 65 else 5 if rsi < 70 else 0)
            )
            if score < MOMENTUM_MIN_SCORE: continue

            candidates.append({
                "ticker": t,
                "setup": "MOMENTUM",
                "source": "momentum_filler",
                "date": today,
                "price": round(cur, 2),
                "buy_above": round(cur * (1 + MOMENTUM_ENTRY_BUFFER), 2),
                "stop": round(cur * (1 - MOMENTUM_SL_PCT), 2),
                "target": round(cur * (1 + MOMENTUM_TP_PCT), 2),
                "score": round(score, 1),
                "perf_5d": round(perf_5d, 1),
                "perf_20d": round(perf_20d, 1),
                "rsi": round(rsi, 1),
                "vol_ratio": round(vol_ratio, 2),
                "rr": round(MOMENTUM_TP_PCT / MOMENTUM_SL_PCT, 2),
                "upside_pct": round(MOMENTUM_TP_PCT * 100, 1),
                "sector": _sector_for(t),
            })
        except Exception:
            continue

    candidates.sort(key=lambda x: -x["score"])
    candidates = candidates[:50]

    save_json(MOMENTUM_CACHE, {
        "updated_at": now_iso(),
        "candidates": candidates,
        "universe_size": len(tickers),
    })
    log(f"momentum: {len(candidates)} kandidaten gefunden (cached)")
    return candidates


def load_momentum_candidates() -> list:
    """Lade Cache wenn frisch, sonst refresh."""
    cache = load_json(MOMENTUM_CACHE)
    if cache and isinstance(cache, dict):
        try:
            ts = cache.get("updated_at", "").replace("Z", "+00:00")
            updated = datetime.fromisoformat(ts)
            age = (datetime.now(timezone.utc) - updated).total_seconds() / 3600
            if age < MOMENTUM_CACHE_MAX_AGE_H:
                cands = cache.get("candidates", [])
                log(f"momentum: cache hit ({age:.1f}h alt, {len(cands)} kandidaten)")
                return cands
        except Exception:
            pass
    return fetch_momentum_universe()


def select_momentum_fillers(state: dict, free_slots: int) -> list:
    """Erstellt pending-Eintraege fuer Momentum-Filler.
    Wird nur aufgerufen wenn Scanner-Signale die Slots nicht voll fuellen."""
    if free_slots <= 0:
        return []
    candidates = load_momentum_candidates()
    if not candidates:
        return []

    busy = {p["ticker"] for p in state.get("open", [])}
    busy |= {p["ticker"] for p in state.get("pending", [])}
    busy |= recently_closed_tickers(state)   # Close-Cooldown (Anti-Churn)

    # Skip historisch geschlossene desselben Tages (nicht zwei mal pro Tag)
    today = today_date().isoformat()
    tracked = {(p.get("ticker"), p.get("signal_date")) for p in
               state.get("closed", []) + state.get("expired", [])}

    fillers = []
    for c in candidates:
        if len(fillers) >= free_slots:
            break
        if c["ticker"] in busy:
            continue
        if (c["ticker"], c["date"]) in tracked:
            continue
        fillers.append({
            "id": f"PAPER_MOM_{c['ticker']}_{c['date']}",
            "ticker": c["ticker"],
            "setup": c["setup"],
            "source": c["source"],
            "sector": c.get("sector", "Unknown"),
            "signal_date": c["date"],
            "entry":        f(c["buy_above"]),
            "stop_initial": f(c["stop"]),
            "target":       f(c["target"]),
            "score":        f(c["score"]),
            "rr":           f(c["rr"]),
            "upside_pct":   f(c["upside_pct"]),
            "added_at": now_iso(),
            "status": "pending",
            "mode": TRADING_MODE,
        })
        busy.add(c["ticker"])
    return fillers


# ---------------------------------------------------------------------------
# Intraday-Momentum-Catcher (2026-06-18) — EXPERIMENT
# ---------------------------------------------------------------------------
def _ny_past(hhmm: str) -> bool:
    """True wenn es in New York schon hhmm oder spaeter ist (Sommer-/Winterzeit-sicher)."""
    hh, mm = (int(x) for x in hhmm.split(":"))
    now = _ny_now()
    return (now.hour, now.minute) >= (hh, mm)


def _is_intraday_eod() -> bool:
    """True im Hard-Close-Fenster vor US-Boersenschluss."""
    return _ny_past(INTRADAY_EOD_NY)


def _is_intraday_entry_cutoff() -> bool:
    """True wenn zu spaet fuer NEUE Intraday-Entries.
    Frueher als _is_intraday_eod: verhindert Minuten-vor-Schluss-Kaeufe (EQNR-Fall 2026-07-15)."""
    return _ny_past(INTRADAY_ENTRY_CUTOFF_NY)


def _is_eu_ticker(ticker: str) -> bool:
    """EU-Ticker an der Exchange-Endung erkennen (SAP.DE, AD.AS, RIO.L ...).
    US-Class-Shares haben KEINEN Punkt mehr wenn sie hier ankommen (BRK.B -> BRK-B,
    siehe ApexScan.normalize_ticker), es kann also nur ein Exchange-Suffix sein."""
    if not ticker or "." not in ticker:
        return False
    return ticker.rsplit(".", 1)[-1].upper() in EU_SUFFIXES


def _eu_entry_blocked(ticker: str) -> str | None:
    """2026-07-17: LIVE-Entry in EU-Titel nur waehrend echter EU-Handelszeit.
    Gibt den Blockier-Grund zurueck (fuer's Log), oder None wenn erlaubt.
    Wichtig: blockiert nur den ENTRY, nicht das Pending — das Signal wartet auf ein
    Fenster, in dem der Preis echt ist, statt auf einem Close-Bar von vor Stunden
    ausgefuehrt zu werden."""
    if not EU_GUARD_ENABLED or not _is_eu_ticker(ticker):
        return None
    try:
        now = datetime.now(timezone.utc)
        if now.weekday() >= 5:
            return "EU-Boerse zu (Wochenende)"
        hhmm = (now.hour, now.minute)
        op  = tuple(int(x) for x in EU_MARKET_OPEN_UTC.split(":"))
        cut = tuple(int(x) for x in EU_ENTRY_CUTOFF_UTC.split(":"))
        if hhmm < op:
            return f"EU-Boerse noch zu (oeffnet {EU_MARKET_OPEN_UTC} UTC)"
        if hhmm >= cut:
            return (f"EU-Entry-Cutoff {EU_ENTRY_CUTOFF_UTC} UTC "
                    f"(Boerse schliesst 15:30 -> Preis waere stale)")
        return None
    except Exception as e:
        log(f"EU-Guard check fail ({e}) -> fail-closed, kein Entry")
        return "EU-Guard-Fehler"


def _persist_intraday_rejects(rejects: list):
    """2026-07-16: Reject-Log schreiben, TAGES-dedupliziert (letzte Beobachtung pro Ticker/Tag).
    Ohne Dedup waeren es ~95 Rejects x 12 Scans/h = unbrauchbar. So bleibt pro Ticker/Tag EIN
    Eintrag mit dem zuletzt gesehenen Zustand + Ablehnungsgrund. Retention 14d.
    Auswertungs-Frage (in 2-3 Wochen): Was wurde aus den Abgelehnten? Sperren
    RANGE_POS_MAX=0.90 / GAIN_MAX=6.0 die staerksten Mover aus (RHI/MAT 16.07.) — oder
    schuetzen sie vor Peak-Kaeufen (4x rot am 10.07.)? Erst Daten, dann Schwellen anfassen."""
    if not rejects:
        return
    try:
        today = today_date().isoformat()
        data = load_json(INTRADAY_REJECTS_FILE) or {}
        if not isinstance(data, dict):
            data = {}
        day = data.setdefault(today, {})
        for r in rejects:
            day[r["ticker"]] = {k: v for k, v in r.items() if k != "ticker"}
            day[r["ticker"]]["ts"] = now_iso()
        # Retention: nur die letzten N Tage behalten
        cutoff = (today_date() - timedelta(days=INTRADAY_REJECTS_KEEP_DAYS)).isoformat()
        data = {d: v for d, v in data.items() if d >= cutoff}
        save_json(INTRADAY_REJECTS_FILE, data)
    except Exception as e:
        log(f"intraday: reject-log write fail: {e}")   # nie den Scan blockieren


def fetch_intraday_signals() -> list:
    """Scant das VOLLE US+EU-Universum auf INTRADAY-Momentum.
    2026-07-10 Fix: Universe = us_tickers.txt + eu_tickers.txt (~826 Ticker) statt
    apex_signals.json (das waren Daily-Basis-Kandidaten von gestern Nacht — falsche Frage).
    Zwei Stufen: (1) 1d-Bar Pre-Filter fuer alle → Top-100 nach gain_from_open,
    (2) 5m-Deep-Scan auf denen. Verhindert yfinance-Rate-Limit-Crash bei 800+ Ticker."""
    try:
        import yfinance as yf
    except ImportError:
        log("intraday: yfinance not installed")
        return []

    # Universe laden. 2026-07-17: EU standardmaessig raus (INTRADAY_EU_ENABLED=False) —
    # nach EU-Close 15:30 UTC sind die 5m-Bars eingefroren und wir wuerden den Peak eines
    # toten Charts kaufen. EU-Edge wird stattdessen ueber den Equity-Tracker vermessen.
    sources = ["us_tickers.txt"]
    if INTRADAY_EU_ENABLED:
        sources.append("eu_tickers.txt")
    universe = []
    for fname in sources:
        try:
            with open(SCRIPT_DIR / fname) as f:
                universe += [x.strip() for x in f.read().split() if x.strip()]
        except Exception as e:
            log(f"intraday: {fname} load fail: {e}")
    universe = sorted(set(universe))
    if not universe:
        log("intraday: universe leer")
        return []
    log(f"intraday: pre-filter {len(universe)} tickers mit 10d-bar (gap+vol-baseline)...")

    # Stufe 1: 10d-Fetch — liefert gain_from_open (heute), prev-close (Gap-Filter),
    # avg-Volumen der Vortage (Vol-Ratio-Baseline). daily_ctx merkt sich pro Ticker.
    try:
        pre = yf.download(universe, period="10d", interval="1d",
                          progress=False, threads=True, auto_adjust=True,
                          group_by="ticker")
    except Exception as e:
        log(f"intraday: pre-fetch fail {e}")
        return []

    daily_ctx = {}   # ticker -> {prev_close, avg_vol}
    pre_scored = []
    for tk in universe:
        try:
            if hasattr(pre.columns, "levels"):
                if tk not in pre.columns.get_level_values(0): continue
                tdf = pre[tk].dropna()
            else:
                tdf = pre.dropna()
            if len(tdf) < 2: continue
            today_row = tdf.iloc[-1]
            o = float(today_row["Open"]); c = float(today_row["Close"])
            if o <= 0 or c < INTRADAY_PRICE_MIN: continue
            prev_close = float(tdf["Close"].iloc[-2])
            # avg-Vol der Vortage (ohne heute)
            prior_vol = tdf["Volume"].iloc[:-1]
            avg_vol = float(prior_vol.mean()) if len(prior_vol) else 0.0
            daily_ctx[tk] = {"prev_close": prev_close, "avg_vol": avg_vol}
            gain = (c / o - 1) * 100
            if INTRADAY_GAIN_MIN <= gain <= INTRADAY_GAIN_MAX:
                pre_scored.append((gain, tk))
        except Exception:
            continue
    pre_scored.sort(reverse=True)
    tickers = [tk for _, tk in pre_scored[:100]]

    # Momentum-Cache-Ticker sicher mit rein (in case sie schon in Bewegung sind)
    for c in (load_momentum_candidates() or []):
        if c.get("ticker") and c["ticker"] not in tickers and len(tickers) < 100:
            tickers.append(c["ticker"])

    if not tickers:
        log("intraday: kein Ticker im gain-Range nach Pre-Filter")
        return []
    log(f"intraday: pre-filter -> {len(tickers)} kandidaten (top-gain: {tickers[:5]})")

    log(f"intraday: deep-scan {len(tickers)} tickers mit 5m-bars...")
    try:
        df = yf.download(
            tickers if len(tickers) > 1 else tickers[0],
            period="1d", interval="5m",
            progress=False, threads=True, auto_adjust=True,
            group_by="ticker",
        )
    except Exception as e:
        log(f"intraday: yfinance fail {e}")
        return []

    cands = []
    _intraday_rejects = []   # 2026-07-16: gesammelte Filter-Rejects (siehe _persist_intraday_rejects)
    for t in tickers:
        try:
            if len(tickers) == 1:
                tdf = df
            elif hasattr(df.columns, "levels"):
                if t not in df.columns.get_level_values(0):
                    continue
                tdf = df[t]
            else:
                continue
            o = tdf["Open"].dropna()
            h = tdf["High"].dropna()
            l = tdf["Low"].dropna()
            c = tdf["Close"].dropna()
            v = tdf["Volume"].dropna()
            if len(c) < 4:   # zu wenig Bars heute
                continue

            open_today = float(o.iloc[0])
            last       = float(c.iloc[-1])
            hi_today   = float(h.max())
            lo_today   = float(l.min())
            if last < INTRADAY_PRICE_MIN or open_today <= 0:
                continue

            gain_from_open = (last / open_today - 1) * 100
            # VWAP heute
            typical = (h + l + c) / 3
            vwap = float((typical * v).sum() / v.sum()) if float(v.sum()) > 0 else last
            above_vwap = last >= vwap
            # Position in Tagesspanne (1.0 = am High, 0 = am Low)
            rng = hi_today - lo_today
            range_pos = (last - lo_today) / rng if rng > 0 else 0.5

            # === Filter mit Reject-Logging (2026-07-16) ===
            # Warum: am 16.07. liefen RHI +7.5%, MAT +6.5%, DXCM +5.7% den ganzen Tag, wir
            # kauften aber nur IR (+3.1%, verblasste). Offene Frage: sperren RANGE_POS_MAX=0.90
            # und GAIN_MAX=6.0 die STAERKSTEN Mover aus? Gegen-Evidenz vom 10.07. (4 Peak-Kaeufe
            # bei range_pos>0.90 = alle rot). n auf beiden Seiten winzig -> messen statt raten.
            # Rejects werden tages-dedupliziert geloggt; Auswertung in 2-3 Wochen: was wurde aus
            # den Abgelehnten? Erst dann ggf. Schwellen anfassen.
            ctx = daily_ctx.get(t, {})
            avg_vol = ctx.get("avg_vol", 0.0)
            today_vol = float(v.sum())
            vol_ratio = (today_vol / avg_vol) if avg_vol > 0 else None

            def _rej(reason):
                _intraday_rejects.append({
                    "ticker": t, "reason": reason,
                    "gain": round(gain_from_open, 2), "range_pos": round(range_pos, 2),
                    "vol_ratio": round(vol_ratio, 2) if vol_ratio is not None else None,
                    "above_vwap": bool(above_vwap), "last": round(last, 2),
                })

            # === Basis-Filter ===
            if gain_from_open < INTRADAY_GAIN_MIN:
                _rej("gain_too_low"); continue
            if gain_from_open > INTRADAY_GAIN_MAX:
                _rej("gain_too_high"); continue      # <- Verdacht: sperrt die staerksten Mover aus
            if not above_vwap:
                _rej("below_vwap"); continue
            if range_pos < INTRADAY_RANGE_POS_MIN:
                _rej("range_pos_too_low"); continue

            # === Anti-Peak-Chase-Filter (2026-07-10, Ansatz B) ===
            # (1) Range-Pos-OBERGRENZE: nicht am absoluten Top kaufen
            if range_pos > INTRADAY_RANGE_POS_MAX:
                _rej("range_pos_too_high"); continue  # <- Verdacht: starke Trends laufen am Hoch
            # (2) Volume-Ratio: heute-Vol vs Vortage-Schnitt — Bestaetigung, kein Blow-off
            if vol_ratio is not None and not (INTRADAY_VOL_RATIO_MIN <= vol_ratio <= INTRADAY_VOL_RATIO_MAX):
                _rej("vol_ratio_out" if vol_ratio < INTRADAY_VOL_RATIO_MIN else "vol_blowoff"); continue
            # (3) Konsolidation: letzter Bar neues Tageshoch = vertikaler FOMO-Spike statt Pullback.
            # 2026-07-10: SOFT-Penalty statt Hard-Skip (war throughput-killer). Ticker fliegt nicht
            # raus, rankt nur niedriger — Pullback-Entries werden bevorzugt, aber starke Trendtage
            # (neues High auf letztem Bar) nicht komplett ausgeschlossen.
            consol_penalty = 0.0
            if len(h) >= INTRADAY_CONSOL_BARS:
                recent_high = float(h.iloc[-INTRADAY_CONSOL_BARS:].max())
                last_bar_high = float(h.iloc[-1])
                if last_bar_high >= recent_high and last_bar_high >= hi_today:
                    consol_penalty = 15.0   # vertikal -> Score-Malus (nicht Skip)
            # (4) Time-Gate: kein Entry vor INTRADAY_MIN_ET_HOUR (Open-Volatility-Falle)
            try:
                last_ts = c.index[-1]
                et_hour = last_ts.tz_convert("America/New_York").hour if last_ts.tzinfo else last_ts.hour
                if et_hour < INTRADAY_MIN_ET_HOUR:
                    _rej("before_10et"); continue
            except Exception:
                pass
            # (5) Gap-Filter: Open vs Vortag-Close — >Gap = News-Spike, nicht reine Intraday-Kraft
            prev_close = ctx.get("prev_close", 0.0)
            if prev_close > 0:
                gap_pct = (open_today / prev_close - 1) * 100
                if abs(gap_pct) > INTRADAY_GAP_MAX_PCT:
                    _rej("gap_too_large"); continue

            # Score: gain + range-position + vwap-distanz + vol-ratio-bonus - consol-penalty
            score = gain_from_open * 3 + range_pos * 20 + ((last / vwap - 1) * 100) * 2
            if vol_ratio is not None:
                score += min(vol_ratio, 3.0) * 3   # moderater Vol-Bonus, gedeckelt
            score -= consol_penalty                # Filter 3: vertikaler Spike rankt niedriger
            cands.append({
                "ticker": t,
                "last": round(last, 2),
                "gain_from_open": round(gain_from_open, 2),
                "range_pos": round(range_pos, 2),
                "above_vwap": above_vwap,
                "vol_ratio": round(vol_ratio, 2) if vol_ratio is not None else None,
                "consol_penalty": consol_penalty,
                "score": round(score, 1),
            })
        except Exception:
            continue

    cands.sort(key=lambda x: -x["score"])
    save_json(INTRADAY_CACHE, {"updated_at": now_iso(), "candidates": cands})
    _persist_intraday_rejects(_intraday_rejects)
    log(f"intraday: {len(cands)} kandidaten (top: {[c['ticker'] for c in cands[:3]]})")
    return cands


def _find_displaceable_swing(state: dict):
    """Option B (2026-07-15): schwaechste verdraengbare Swing-Position, damit Intraday
    seine Reserve-Slots zurueckholen kann wenn Scanner/Momentum alles vollgemacht haben.
    STRENG geschuetzt: NUR Momentum-Filler + rescued Intradays (schwache Setups, WR ~41-42%),
    NIE ein frischer Scanner-BREAKOUT (WR 70%), NIE ein Runner, NIE etwas Gruenes.
    Returns die schwaechste Kandidat-Position (tiefster pnl) oder None."""
    cands = []
    for p in state.get("open", []):
        is_weak = (p.get("source") == "momentum_filler") or p.get("intraday_rescued")
        if not is_weak:
            continue                                   # Scanner-BREAKOUT: unantastbar
        if int(p.get("ladder_step", 0)) > 0 or p.get("trailing_active"):
            continue                                   # Runner: unantastbar
        if f(p.get("pnl_pct")) >= 0.0:
            continue                                   # laeuft (>=0): nicht kicken
        cands.append(p)
    return min(cands, key=lambda p: f(p.get("pnl_pct"))) if cands else None


def select_intraday_plays(state: dict, dry_run: bool = False) -> list:
    """Oeffnet Intraday-Plays DIREKT (market entry, kein pending/trigger).
    Nur waehrend Marktstunden, vor EOD-Fenster, mit freien Slots + Cash + Sub-Limit.
    Option B: verdraengt bei Bedarf schwache Swing-Positionen bis zur Intraday-Reserve."""
    events = []
    if not INTRADAY_ENABLED:
        return events
    if _is_intraday_entry_cutoff():
        log(f"intraday: Entry-Cutoff ({INTRADAY_ENTRY_CUTOFF_NY} New York) -> keine neuen Entries "
            f"(zu wenig Restlaufzeit vor EOD)")
        return events

    open_pos = state.get("open", [])
    # Sub-Limit: max INTRADAY_MAX_POSITIONS gleichzeitig
    # 2026-07-11 AP1: rescued zaehlen NICHT gegen das Intraday-Sub-Limit (sind Swing)
    intraday_open = [p for p in open_pos
                     if p.get("source") == "intraday_momentum" and not p.get("intraday_rescued")]
    if len(intraday_open) >= INTRADAY_MAX_POSITIONS:
        log(f"intraday: sub-limit erreicht ({len(intraday_open)}/{INTRADAY_MAX_POSITIONS})")
        return events
    # Cash-Check: raus nur wenn kein Cash UND keine Verdraengung Cash freigeben kann.
    if state.get("cash", 0) < POSITION_SIZE:
        can_free = len(open_pos) >= MAX_POSITIONS and _find_displaceable_swing(state) is not None
        if not can_free:
            log("intraday: cash < position_size (keine Verdraengung moeglich)")
            return events

    cands = fetch_intraday_signals()
    if not cands:
        return events

    busy = {p["ticker"] for p in open_pos} | {p["ticker"] for p in state.get("pending", [])} | recently_closed_tickers(state)
    # nicht denselben Ticker am selben Tag zweimal (auch nach Close)
    today = today_date().isoformat()
    tracked = {p.get("ticker") for p in state.get("closed", [])
               if str(p.get("closed_at", "")).startswith(today)
               and p.get("source") == "intraday_momentum"}

    n_free_intra  = INTRADAY_MAX_POSITIONS - len(intraday_open)
    # Option B: Intraday darf bis zur RESERVE-Floor (INTRADAY_RESERVED_SLOTS) schwache
    # Swing-Positionen verdraengen — aber max 1 pro Run (Churn-Schutz). Ueber die Reserve
    # hinaus (bis INTRADAY_MAX) nur echte freie Slots. Slot-Sicherung passiert im Loop.
    floor_deficit = max(0, INTRADAY_RESERVED_SLOTS - len(intraday_open))
    can_open = n_free_intra

    prices = batch_prices([c["ticker"] for c in cands[:can_open + 5]])
    opened = 0
    displaced = 0   # Option B: max 1 Verdraengung pro Run (Churn-Schutz)
    for c in cands:
        if opened >= can_open:
            break
        tk = c["ticker"]
        if tk in busy or tk in tracked:
            continue
        # === Slot-Sicherung (Option B) ===
        if len(state["open"]) >= MAX_POSITIONS:
            # Global voll: nur per Verdraengung, und nur bis zur Intraday-Reserve, max 1/Run.
            if displaced >= 1 or floor_deficit <= 0:
                log("intraday: global voll (Reserve erreicht oder Verdraengung schon genutzt)")
                break
            victim = _find_displaceable_swing(state)
            if victim is None:
                log("intraday: global voll + kein verdraengbarer Slot")
                break
            vprice = victim.get("current_price") or victim.get("entry_actual")
            vpnl = f(victim.get("pnl_pct"))
            if not dry_run:
                close_position(state, victim, vprice, "Displaced by intraday")
                # close_position entfernt NICHT aus open (dok. Pattern) -> explizit raus
                state["open"] = [q for q in state["open"] if q.get("id") != victim.get("id")]
            events.append({
                "event": "displaced_by_intraday", "id": victim.get("id"), "ts": now_iso(),
                "ticker": victim["ticker"], "for_ticker": tk, "victim_pnl_pct": vpnl,
            })
            log(f"  DISPLACE: {victim['ticker']} ({vpnl:+.1f}%, {victim.get('source')}) "
                f"-> Slot fuer Intraday {tk}")
            displaced += 1
            floor_deficit -= 1
        if state.get("cash", 0) < POSITION_SIZE:
            break
        cur = prices.get(tk, c["last"])
        if cur is None or cur < INTRADAY_PRICE_MIN:
            continue
        pending_like = {
            "id": f"PAPER_INTRA_{tk}_{today}_{datetime.now(timezone.utc).strftime('%H%M')}",
            "ticker": tk,
            "setup": "INTRADAY",
            "source": "intraday_momentum",
            "sector": _sector_for(tk),
            "signal_date": today,
            "stop_initial": round(cur * (1 - INTRADAY_SL_PCT), 2),
            "target":       round(cur * (1 + INTRADAY_TP_PCT), 2),
            "score":        c["score"],
            "rr":           round(INTRADAY_TP_PCT / INTRADAY_SL_PCT, 2),
            "upside_pct":   round(INTRADAY_TP_PCT * 100, 1),
            "gain_from_open": c["gain_from_open"],
        }
        if not dry_run:
            open_position(state, pending_like, cur)
        events.append({
            "event": "intraday_open", "id": pending_like["id"], "ts": now_iso(),
            "ticker": tk, "entry": cur, "gain_from_open": c["gain_from_open"],
            "score": c["score"], "mode": TRADING_MODE,
        })
        log(f"  INTRADAY OPEN: {tk} @ ${cur:.2f} (gain_from_open {c['gain_from_open']:+.1f}%, "
            f"TP ${pending_like['target']}, SL ${pending_like['stop_initial']})")
        busy.add(tk)
        opened += 1
    return events


# ---------------------------------------------------------------------------
# Signal selection: Top-1 BREAKOUT per scan-day
# ---------------------------------------------------------------------------
def select_new_signals(state: dict, signals: list) -> list:
    """Return list of new pending entries to add (Top-1 BREAKOUT per scan-day)."""
    if not signals or not LEGACY_SCANNER_ENABLED:
        return []

    # Freshness gate: nur Signale jünger als MAX_TRIGGER_DAYS aufnehmen
    today = today_date()
    cutoff = today - timedelta(days=MAX_TRIGGER_DAYS)

    # 2026-06-10: Top-1/Tag-Regel ABGESCHAFFT (fuehrte zu Unter-Auslastung:
    # 3 Slots leer + $200 idle waehrend mehrere Elite-Signale ignoriert wurden).
    # Neue Logik: ALLE qualifizierten BREAKOUTs der letzten MAX_TRIGGER_DAYS sammeln,
    # nach Score sortieren, freie Slots auffuellen.

    # Tracked-Keys (schon gesehen) + bereits gehaltene/pending Tickers
    tracked_keys = set()
    for bucket in ("pending", "open", "closed", "expired"):
        for p in state.get(bucket, []):
            tracked_keys.add((p.get("ticker"), p.get("signal_date")))
    busy_tickers = {p["ticker"] for p in state.get("open", [])}
    busy_tickers |= {p["ticker"] for p in state.get("pending", [])}
    # Close-Cooldown: gerade geschlossene Ticker NICHT sofort wieder aufnehmen (Anti-Churn)
    busy_tickers |= recently_closed_tickers(state)

    # Alle qualifizierten, frischen Kandidaten flach sammeln
    candidates = []
    _ev_skipped, _ev_nodata = 0, 0
    for s in signals:
        if not passes_tg_gate(s):
            continue
        d = s.get("date")
        if not d:
            continue
        try:
            d_dt = datetime.fromisoformat(d).date()
            if d_dt < cutoff:
                continue
        except Exception:
            continue
        ticker = s["ticker"]
        if ticker in busy_tickers:
            continue                          # schon offen oder pending
        if (ticker, d) in tracked_keys:
            continue                          # diesen (Ticker, Datum)-Eintrag schon getrackt
        # === EREIGNIS-FILTER (2026-09-10) — s. EVENT_FILTER_ENABLED ===
        # BEWUSST GANZ AM ENDE der Kette: davor stehen die billigen strukturellen Checks
        # (Frische, busy, tracked). Steht der Filter vorne, zaehlt er Monate alter Signale
        # mit und der Log-Zaehler suggeriert eine Haerte, die es nicht gibt.
        # Fail-closed: fehlt der Upside-Wert UND ist kein Gap da, wird nicht gekauft.
        if EVENT_FILTER_ENABLED and s.get("setup") == "BREAKOUT":
            _up = s.get("cat_analyst_upside")
            _gap = f(s.get("cat_gap_pct"))
            if not ((_up is not None and _up >= EVENT_MIN_UPSIDE) or _gap >= EVENT_MIN_GAP):
                _ev_skipped += 1
                if _up is None:
                    _ev_nodata += 1
                continue
        candidates.append(s)

    if _ev_skipped:
        log(f"  Ereignis-Filter: {_ev_skipped} Signale verworfen "
            f"(davon {_ev_nodata} mangels Analysten-Daten), {len(candidates)} bleiben")

    if not candidates:
        return []

    # Dedup pro Ticker: behalte hoechsten Score (gleicher Ticker an mehreren Tagen)
    best_per_ticker = {}
    for s in candidates:
        t = s["ticker"]
        if t not in best_per_ticker or f(s.get("score")) > f(best_per_ticker[t].get("score")):
            best_per_ticker[t] = s
    candidates = list(best_per_ticker.values())

    # 2026-07-15: Pick-Ranking via Sweet-Spot-Band (statt rohem Score). BREAKOUT im Band
    # [90,120) = Tier 1 (nach Score), ausserhalb = Tier 0 (nach Naehe zum Band-Zentrum).
    # Vereinheitlicht mit Telegram (TG_SWEET_BAND). Reines Re-Ranking, kein Signal-Loss.
    if PICK_BAND:
        lo, hi, mid = PICK_BAND[0], PICK_BAND[1], (PICK_BAND[0] + PICK_BAND[1]) / 2
        def _pick_rank(x):
            sc = f(x.get("score"))
            # Schema B: VCP-first (ATR-Kontraktion) VOR dem Band. Non-BREAKOUT: vcp=0, Band-Tier 1
            # wie bisher. Prepend als oberste Sortier-Ebene -> VCP-Kandidaten zuerst ins Buch.
            vcp = 1 if (VCP_PICK_PRIORITY and f(x.get("cat_vcp_strength")) > 0) else 0
            if x.get("setup") != "BREAKOUT":
                return (0, 1, sc)
            if lo <= sc < hi:
                return (vcp, 1, sc)
            return (vcp, 0, -abs(sc - mid))
        candidates.sort(key=_pick_rank, reverse=True)
    else:
        candidates.sort(key=lambda x: (1 if (VCP_PICK_PRIORITY and f(x.get("cat_vcp_strength")) > 0) else 0,
                                       f(x.get("score"))), reverse=True)

    # Option B (2026-07-15): Scanner-BREAKOUT ist das BESTE Setup (WR ~70%) und darf ALLE
    # physisch freien Slots nutzen — NICHT nur das SWING-Teilbudget. Vorher deckelte
    # SWING_MAX=4 auch den Scanner; rescued Intradays fuellten das Budget -> 0/6 BREAKOUTs
    # in KW29 gekauft trotz 3 leeren Slots. Die Intraday-Reserve wird jetzt durch
    # Verdraengung geschuetzt (select_intraday_plays), nicht durch Leer-Halten von Slots.
    used_slots = len(state.get("open", [])) + len(state.get("pending", []))
    free_slots = max(0, MAX_POSITIONS - used_slots)
    if free_slots == 0:
        return []

    new_pending = []
    for top in candidates[:free_slots]:
        sigdate = top["date"]
        new_pending.append({
            "id": f"PAPER_{top['ticker']}_{sigdate}",
            "ticker": top["ticker"],
            "setup": top["setup"],
            "source": "scanner",
            "sector": top.get("sector", "Unknown"),
            "signal_date": sigdate,
            "entry":  f(top.get("buy_above")),
            "stop_initial": f(top.get("stop")),
            "target": f(top.get("target")),
            "score": f(top.get("score")),
            "rr":    f(top.get("rr")),
            "upside_pct": f(top.get("upside_pct")),
            "added_at": now_iso(),
            "status": "pending",
            "mode": TRADING_MODE,
        })
    return new_pending


# ---------------------------------------------------------------------------
# ApexScan 2: Quartalszahlen-Signale
# ---------------------------------------------------------------------------
def _ny_now() -> datetime:
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York"))


def fresh_scan2_signals(state: dict) -> list:
    """Signale des letzten Scans, die noch nicht gekauft wurden (staerkste Ueberraschung zuerst).
    Nur der neueste Scan-Tag zaehlt: ein Signal gilt fuer die naechste Sitzung und verfaellt dann."""
    if not SCAN2_ENABLED:
        return []
    data = load_json(SCAN2_FILE) or {}
    last = data.get("last_bar")
    try:
        age = (_ny_now().date() - date.fromisoformat(last)).days
    except (TypeError, ValueError):
        return []
    if not 1 <= age <= SCAN2_MAX_AGE_DAYS:
        return []
    seen = {(p.get("ticker"), p.get("signal_date")) for b in ("pending", "open", "closed", "expired")
            for p in state.get(b, [])}
    busy = {p["ticker"] for b in ("open", "pending") for p in state.get(b, [])}
    out = [s for s in data.get("open", [])
           if s.get("signal_date") == last and s.get("entry_date") is None
           and s["ticker"] not in busy and (s["ticker"], last) not in seen]
    return sorted(out, key=lambda s: -f(s.get("surprise")))


def open_scan2_positions(state: dict, dry_run: bool = False) -> list:
    """Kauft frische ApexScan-2-Signale direkt zum aktuellen Kurs (1. Lauf nach der Eroeffnung)."""
    sigs = fresh_scan2_signals(state)
    if not sigs:
        return []
    prices = batch_prices([s["ticker"] for s in sigs])
    events = []
    recompute_stats(state)
    target = state["stats"]["equity"] * SCAN2_SIZE_PCT
    for s in sigs:
        tk, cur = s["ticker"], prices.get(s["ticker"])
        size = round(min(target, state["cash"] * 0.99), 2)      # 1 % Luft fuer Kursbewegung bis zur Ausfuehrung
        full = len(state["open"]) >= SCAN2_MAX_POSITIONS
        if full or size < target * 0.5 or size < 10:
            why = f"alle {SCAN2_MAX_POSITIONS} Plaetze belegt" if full else "zu wenig freies Geld"
            log(f"  scan2: {tk} nicht gekauft — {why}")
            if not dry_run:
                state["expired"].append({"id": f"PAPER_S2_{tk}_{s['signal_date']}", "ticker": tk, "source": "scan2",
                                         "setup": "EARNINGS", "signal_date": s["signal_date"], "status": "expired",
                                         "expired_at": now_iso(), "expired_reason": why})
            continue
        if not cur or cur <= 0:
            log(f"  scan2: {tk} ohne Kurs, naechster Lauf versucht es erneut")
            continue
        pend = {
            "id": f"PAPER_S2_{tk}_{s['signal_date']}", "ticker": tk, "setup": "EARNINGS",
            "source": "scan2", "sector": _sector_for(tk), "signal_date": s["signal_date"],
            "entry": cur, "stop_initial": round(cur * (1 - SCAN2_STOP_PCT), 2),
            "target": 0.0,                       # kein Kursziel, Verkauf nach Zeit
            "score": 0.0, "rr": 0.0, "upside_pct": 0.0,
            "surprise": s.get("surprise"), "reaction": s.get("reaction"), "sessions": [], "size_usd": size,
        }
        if not dry_run and not open_position(state, pend, cur):
            continue
        events.append({"event": "open", "id": pend["id"], "ts": now_iso(), "ticker": tk,
                       "entry_signal": cur, "entry_actual": cur, "mode": TRADING_MODE, "source": "scan2"})
        log(f"  SCAN2 OPEN: {tk} ${size:.0f} @ ${cur:.2f} (Ueberraschung {f(s.get('surprise')):.2f}% vom Kurs)")
    return events


def settle_demo(state: dict) -> list:
    """Zieht nach, was bei eToro schon passiert ist: Stop dort ausgeloest, von Hand verkauft, Kauf abgelehnt."""
    import apex_etoro_mirror as M
    events, keep = [], []
    for p in state["open"]:
        if p.get("source") != "scan2":
            keep.append(p)
            continue
        why = M.not_bought(p)
        if p.get("etoro_close_rate"):
            hit = p["etoro_close_rate"] <= p["stop"] * 1.01
            close_position(state, p, p["etoro_close_rate"], "Stop Loss (Notbremse)" if hit else "bei eToro geschlossen")
            M.adopt_result(state["closed"][-1])
            c = state["closed"][-1]
            events.append({"event": "close", "id": p["id"], "ts": now_iso(), "ticker": p["ticker"],
                           "exit_price": c["exit_price"], "reason": c["exit_reason"], "pnl_pct": c["pnl_pct"]})
        elif why:
            state["expired"].append({**p, "status": "expired", "expired_at": now_iso(), "expired_reason": why})
            state["cash"] += p["size_usd"]
            events.append({"event": "expired", "id": p["id"], "ts": now_iso(), "ticker": p["ticker"], "reason": why})
        else:
            p["pnl_pct"] = (p["current_price"] / p["entry_actual"] - 1) * 100
            p["pnl_usd"] = p["size_usd"] * p["pnl_pct"] / 100
            keep.append(p)
    state["open"] = keep
    return events


def notify_private(state: dict, market_open: bool, account_ok: bool):
    import apex_notify as N
    now = _ny_now()
    day = now.date().isoformat()
    N.report_trades(state)
    data = load_json(SCAN2_FILE) or {}
    try:
        from apex_scan2 import summary
        ledger = summary(data.get("closed", []))
    except Exception:
        ledger = ""
    N.report_week(state, now, ledger)
    if market_open and not account_ok:
        N.warn_once(state, "etoro", day, "eToro-Demo ist nicht erreichbar. Bis es wieder geht, wird nichts gekauft.")
    try:
        old = (now.date() - date.fromisoformat(data["last_bar"])).days > SCAN2_MAX_AGE_DAYS
    except (KeyError, TypeError, ValueError):
        old = True
    if market_open and old:
        N.warn_once(state, "scan", day, "Der Scanner hat seit Tagen keinen neuen Stand geliefert. Es gibt gerade keine Signale.")


def scan2_exit_reason(p: dict, stop_hit: bool, market_open: bool, now_ny: datetime) -> str | None:
    """Zaehlt echte Handelstage mit (Feiertage zaehlen so nicht) und nennt den Verkaufsgrund."""
    if market_open:
        d = now_ny.date().isoformat()
        if d not in p.setdefault("sessions", []):
            p["sessions"].append(d)
    if stop_hit:
        return "Stop Loss (Notbremse)"
    n = len(p.get("sessions", []))
    if market_open and (n > SCAN2_HOLD_SESSIONS or
                        (n == SCAN2_HOLD_SESSIONS and now_ny.hour * 60 + now_ny.minute >= 15 * 60 + 45)):
        return "Time Exit"
    return None


# ---------------------------------------------------------------------------
# Manual Overrides (Phase 2) — User/Claude editiert apex_manual_overrides.json,
# Trader liest jeden Run und wendet noch-nicht-applied Eintraege an.
# ---------------------------------------------------------------------------
def apply_manual_overrides(state: dict, dry_run: bool = False) -> list:
    """Liest apex_manual_overrides.json, wendet alle Eintraege mit applied_at=null an.

    Schema (Key = Ticker, Wert = Override-Dict):
        {
          "AFRM": {
            "sl":    70.50,      // optional: SL setzen (max(old, new) -> niemals nach unten)
            "tp":    null,       // optional: TP ueberschreiben
            "close": false,      // optional: sofort schliessen
            "note":  "SL auf BE gezogen",
            "set_at":     "2026-06-07T15:30:00Z",
            "applied_at": null   // wird vom Trader gesetzt
          }
        }
    """
    overrides = load_json(OVERRIDES_FILE)
    if not overrides or not isinstance(overrides, dict):
        return []
    events = []
    changed = False
    for key, ov in overrides.items():
        if key.startswith("_"):
            continue   # _meta, _instructions, etc.
        if not isinstance(ov, dict):
            continue
        if ov.get("applied_at"):
            continue   # bereits angewandt

        # Position via Ticker finden (in open list)
        pos = next((p for p in state["open"] if p["ticker"] == key), None)
        if pos is None:
            log(f"  override: {key} - keine offene Position gefunden, skip")
            ov["applied_at"] = now_iso()
            ov["apply_result"] = "no_open_position"
            changed = True
            continue

        # SL
        if ov.get("sl") is not None:
            new_sl = f(ov["sl"])
            old_sl = pos["stop"]
            pos["stop"] = max(old_sl, new_sl)
            if pos["stop"] != old_sl:
                pos["stop_set_at"] = now_iso()
            # Trailing-Ladder konsistent halten: wenn manuell hoeher als naechste Stufe -> Stufe upgrade
            entry = pos.get("entry_actual", pos.get("entry"))
            if entry:
                for step_idx, (_, sl_mult) in enumerate(TRAIL_LADDER, start=1):
                    if pos["stop"] >= entry * sl_mult:
                        pos["ladder_step"] = max(int(pos.get("ladder_step", 0)), step_idx)
                pos["trailing_active"] = pos["ladder_step"] > 0 or pos.get("trailing_active", False)
            events.append({
                "event": "manual_override", "id": pos["id"], "ts": now_iso(),
                "ticker": pos["ticker"], "field": "sl",
                "old": old_sl, "new": pos["stop"],
                "note": ov.get("note", ""),
            })
            log(f"  override: {key} SL ${old_sl:.2f} -> ${pos['stop']:.2f}  ({ov.get('note', '')})")

        # TP
        if ov.get("tp") is not None:
            new_tp = f(ov["tp"])
            old_tp = pos["target"]
            pos["target"] = new_tp
            events.append({
                "event": "manual_override", "id": pos["id"], "ts": now_iso(),
                "ticker": pos["ticker"], "field": "tp",
                "old": old_tp, "new": new_tp,
                "note": ov.get("note", ""),
            })
            log(f"  override: {key} TP ${old_tp:.2f} -> ${new_tp:.2f}  ({ov.get('note', '')})")

        # CLOSE NOW
        if ov.get("close") is True:
            cur = pos.get("current_price", pos["entry_actual"])
            if not dry_run:
                close_position(state, pos, cur, "Manual Close")
                # BUGFIX 2026-06-19: Position MUSS aus open entfernt werden, sonst
                # doppelt gezaehlt (closed + open). close_position fuegt nur zu closed
                # + gibt Cash, entfernt aber NICHT aus open (anders als update_open_positions).
                state["open"] = [p for p in state["open"] if p.get("id") != pos.get("id")]
            events.append({
                "event": "manual_override", "id": pos["id"], "ts": now_iso(),
                "ticker": pos["ticker"], "field": "close",
                "exit_price": cur, "note": ov.get("note", ""),
            })
            log(f"  override: {key} CLOSE @ ${cur:.2f}  ({ov.get('note', '')})")

        ov["applied_at"] = now_iso()
        ov["apply_result"] = "ok"
        changed = True

    if changed and not dry_run:
        save_json(OVERRIDES_FILE, overrides)
    return events


# ---------------------------------------------------------------------------
# Replacement-Logik (Phase 1) — voller Slot, neues Top-Signal kommt
# ---------------------------------------------------------------------------
def find_signal_in_pool(ticker: str, signal_date: str) -> dict | None:
    """Lookup original signal dict aus apex_signals.json (fuer Catalyst-Check)."""
    sigs = load_json(SIGNALS_FILE) or []
    for s in sigs:
        if s.get("ticker") == ticker and s.get("date") == signal_date:
            return s
    return None


def is_replacement_eligible(pending: dict, state: dict) -> tuple[bool, str, dict | None]:
    """Prueft ob Pending-Signal eine bestehende Position ersetzen darf.
    Returns (eligible, reason, position_to_replace_or_None)."""
    open_pos = state.get("open") or []
    if len(open_pos) < MAX_POSITIONS:
        return False, "slot frei, kein Replacement noetig", None

    # 1. Neues Signal muss Score >= REPLACEMENT_MIN_SCORE
    new_score = f(pending.get("score"))
    if new_score < REPLACEMENT_MIN_SCORE:
        return False, f"score {new_score:.0f} < {REPLACEMENT_MIN_SCORE:.0f}", None

    # 2. Catalyst-Requirement: Pocket Pivot ODER Gap >= 2%
    sig = find_signal_in_pool(pending["ticker"], pending["signal_date"])
    if sig is None:
        return False, "Original-Signal nicht gefunden im apex_signals.json", None
    has_pp  = bool(sig.get("cat_pocket_pivot"))
    gap_pct = f(sig.get("cat_gap_pct"))
    has_gap = gap_pct >= 2.0
    if not (has_pp or has_gap):
        return False, "kein Pocket Pivot und kein Gap >= 2%", None

    # 3. Schwaechste Position finden (lowest current pnl_pct)
    weakest = min(open_pos, key=lambda p: f(p.get("pnl_pct")))
    weakest_pnl = f(weakest.get("pnl_pct"))

    # 4. Schwaechste muss im Plus sein (mind. REPLACEMENT_WEAKEST_MIN_PNL)
    if weakest_pnl < REPLACEMENT_WEAKEST_MIN_PNL:
        return False, (f"schwaechste {weakest['ticker']} bei {weakest_pnl:+.2f} % "
                       f"(< +{REPLACEMENT_WEAKEST_MIN_PNL} %)"), None

    return True, (f"OK: ersetze {weakest['ticker']} ({weakest_pnl:+.2f} %) "
                  f"durch {pending['ticker']} (score {new_score:.0f}, "
                  f"PP={has_pp}, Gap={gap_pct:.1f}%)"), weakest


# ---------------------------------------------------------------------------
# Pending -> Open (Trigger check)
# ---------------------------------------------------------------------------
def trigger_pending(state: dict, dry_run: bool = False) -> list:
    """Walk pending list, expire stale, trigger if price >= entry. Returns events."""
    if not state["pending"]:
        return []

    today = today_date()
    events = []
    still_pending = []

    # Bulk price fetch: today's high for ALL pending tickers
    tickers = list({p["ticker"] for p in state["pending"]})
    highs = get_today_high(tickers)
    prices = batch_prices(tickers)

    # Re-Validation-Lookup: Ticker+Setup, die in der LATEST Scan-Date erneut auftauchen,
    # gelten als "re-validiert" und kriegen ihren signal_date refreshed (kein Expire).
    latest_signals = load_json(SIGNALS_FILE) or []
    latest_scan_date = max((s.get("date") for s in latest_signals if s.get("date")),
                           default=None)
    revalidated_map = {}
    if latest_scan_date:
        for s in latest_signals:
            if (s.get("date") == latest_scan_date and
                s.get("setup") in ALLOWED_SETUPS and
                passes_tg_gate(s)):
                revalidated_map[(s["ticker"], s["setup"])] = s

    open_tickers = {q["ticker"] for q in state["open"]}
    cooldown = recently_closed_tickers(state)
    for p in state["pending"]:
        # 0. Anti-Churn-Guard (2026-06-22): Ticker bereits offen ODER gerade geschlossen
        # -> Pending verfaellt, KEIN Re-Open. Fix fuer ASML-Duplicate-Re-Entry.
        if p["ticker"] in open_tickers or p["ticker"] in cooldown:
            p["status"] = "expired"
            p["expired_at"] = now_iso()
            if not dry_run:
                state["expired"].append(p)
            events.append({"event": "expired", "id": p["id"], "ts": now_iso(),
                           "ticker": p["ticker"], "reason": "anti-churn: offen/Cooldown"})
            log(f"  expired (anti-churn): {p['ticker']} — offen oder kuerzlich geschlossen")
            continue

        # 1. Expiry check
        try:
            sig_date = datetime.fromisoformat(p["signal_date"]).date()
            days_since = (today - sig_date).days
        except Exception:
            days_since = 0

        if days_since > MAX_TRIGGER_DAYS:
            # Re-Validierung: taucht (Ticker, Setup) in der neuesten Scan wieder auf?
            revalid = revalidated_map.get((p["ticker"], p["setup"]))
            if revalid and revalid.get("date") != p.get("signal_date"):
                # Frisch validiert -> Signal-Daten refreshen, signal_date update
                old_sd = p["signal_date"]
                p["signal_date"]   = revalid["date"]
                p["entry"]         = f(revalid.get("buy_above"))
                p["stop_initial"]  = f(revalid.get("stop"))
                p["target"]        = f(revalid.get("target"))
                p["score"]         = f(revalid.get("score"))
                p["rr"]            = f(revalid.get("rr"))
                p["upside_pct"]    = f(revalid.get("upside_pct"))
                p["revalidated_at"] = now_iso()
                events.append({
                    "event": "revalidated", "id": p["id"], "ts": now_iso(),
                    "ticker": p["ticker"], "old_signal_date": old_sd,
                    "new_signal_date": revalid["date"],
                })
                log(f"  revalidated: {p['ticker']} ({old_sd} -> {revalid['date']})")
                # Trigger-Check unten greift mit neuen Daten
            else:
                p["status"] = "expired"
                p["expired_at"] = now_iso()
                state["expired"].append(p)
                events.append({"event": "expired", "id": p["id"], "ts": now_iso(),
                               "ticker": p["ticker"],
                               "reason": f"no trigger after {days_since}d, nicht re-validiert"})
                log(f"  expired: {p['ticker']} (signal {p['signal_date']}, "
                    f"{days_since}d alt, nicht re-validiert)")
                continue

        # 1b. EU-Takt-Guard (2026-07-17): EU-Boerse schliesst 15:30 UTC, wir laufen bis
        # 21:00 -> ausserhalb des Fensters waere jeder Kurs ein alter Close-Bar. Bewusst
        # NACH dem Expiry-Check: das Signal soll normal verfallen duerfen, nur eben nicht
        # auf toten Daten ausgefuehrt werden. Bleibt pending -> naechster Run im Fenster
        # (13:00-15:15 UTC) fuehrt aus.
        eu_block = _eu_entry_blocked(p["ticker"])
        if eu_block:
            still_pending.append(p)
            log(f"  EU-Guard: {p['ticker']} wartet — {eu_block}")
            continue

        # 2. Capacity & cash checks
        # === Phase-1 Replacement: wenn Slots voll, pruefe ob Pending qualifiziert ===
        if len(state["open"]) >= MAX_POSITIONS:
            eligible, reason, to_replace = is_replacement_eligible(p, state)
            if eligible and to_replace is not None:
                # Trigger-Preis trotzdem checken bevor wir was anfassen
                high_today = highs.get(p["ticker"])
                if high_today is None or high_today < p["entry"]:
                    still_pending.append(p)
                    continue
                # OK: schwaechste Position schliessen, Slot wird frei
                log(f"  REPLACEMENT: {reason}")
                cur_replace = prices.get(to_replace["ticker"], to_replace.get("entry_actual"))
                if not dry_run:
                    # Use close_position helper to keep stats clean
                    close_position(state, to_replace, cur_replace, "Replacement Exit")
                events.append({
                    "event": "replacement", "id": p["id"], "ts": now_iso(),
                    "ticker": p["ticker"], "replaced_ticker": to_replace["ticker"],
                    "replaced_pnl_pct": f(to_replace.get("pnl_pct")),
                    "reason": reason,
                })
                # state["open"] hat jetzt einen Slot frei -> fallthrough zur normalen Trigger-Logik unten
            else:
                still_pending.append(p)
                continue

        if state["cash"] < POSITION_SIZE:
            still_pending.append(p)
            continue

        # 3. Trigger check: today's HIGH must touch entry
        high_today = highs.get(p["ticker"])
        cur_price = prices.get(p["ticker"])
        if high_today is None or cur_price is None:
            still_pending.append(p)  # data fail: retry next run
            continue

        if high_today >= p["entry"]:
            # === ENTRY-DRIFT-GATE (2026-08-27) — modus-unabhaengig ===
            # Der Trigger feuert auf dem TAGES-High. Steht der Kurs jetzt weit davon weg, ist
            # der Fill unten eine Fiktion: `entry_actual` nimmt den Trigger als BODEN und
            # deckelt bei +0.5%, bucht also einen Preis, den es in dem Moment nicht gibt.
            if ENTRY_DRIFT_GATE_ENABLED:
                drift_pct = (cur_price / p["entry"] - 1) * 100
                if abs(drift_pct) > ENTRY_DRIFT_GATE_PCT:
                    p["status"] = "expired"
                    p["expired_at"] = now_iso()
                    p["expired_reason"] = "entry_drift"
                    state["expired"].append(p)
                    events.append({
                        "event": "expired", "id": p["id"], "ts": now_iso(),
                        "ticker": p["ticker"], "entry_signal": p["entry"],
                        "cur_price": cur_price, "drift_pct": round(drift_pct, 2),
                        "reason": f"entry-drift {drift_pct:+.2f}% > {ENTRY_DRIFT_GATE_PCT}% "
                                  f"— Kurs vom Trigger weg, kein Retry",
                    })
                    log(f"  PARKED (entry-drift): {p['ticker']} Trigger ${p['entry']:.2f} vs "
                        f"aktuell ${cur_price:.2f} ({drift_pct:+.2f}%) — Fill waere fiktiv")
                    continue
            # FIRE
            entry_actual = max(p["entry"], min(cur_price, p["entry"] * 1.005))
            # Simulate fill: at entry if high>=entry, but cap slippage at +0.5%
            opened = True
            if not dry_run:
                opened = open_position(state, p, entry_actual)
            if not opened:
                # 2026-08-03 (MHK-Endlosschleife): Gap-Gate-Rollback -> Signal PARKEN.
                # trigger_pending nimmt p hier aus pending, und open_position nahm es beim
                # Rollback wieder aus open -> p war danach in KEINEM Bucket, also auch nicht
                # in tracked_keys -> select_new_signals hat es jeden Run frisch aufgenommen.
                # Ergebnis: 31 Phantom-"open"-Events in 2.5h, alle 5 Min, ohne echte Order.
                # Ein gap-gate-Reject ist endgueltig (Setup >3% gedriftet = nicht mehr das
                # Setup des Scanners), also expired statt Retry.
                p["status"] = "expired"
                p["expired_at"] = now_iso()
                p["expired_reason"] = "gap_gate"
                state["expired"].append(p)
                events.append({
                    "event": "expired", "id": p["id"], "ts": now_iso(),
                    "ticker": p["ticker"],
                    "reason": "gap-gate rollback: Setup >3% gedriftet, kein Retry",
                })
                log(f"  PARKED (gap-gate): {p['ticker']} — Signal verbraucht, kein Retry")
                continue
            events.append({
                "event": "open", "id": p["id"], "ts": now_iso(),
                "ticker": p["ticker"], "entry_signal": p["entry"],
                "entry_actual": entry_actual, "mode": TRADING_MODE,
            })
            log(f"  TRIGGER: {p['ticker']} @ ${entry_actual:.2f} (signal entry ${p['entry']:.2f}, high ${high_today:.2f})")
        else:
            still_pending.append(p)

    state["pending"] = still_pending
    return events


def open_position(state: dict, pending: dict, entry_actual: float) -> bool:
    """Move from pending to open. Gibt False zurueck, wenn der Open zurueckgerollt
    wurde (Gap-Gate) — der Aufrufer MUSS das Signal dann parken, sonst wird es jeden
    Run neu aufgenommen (MHK-Endlosschleife 2026-08-03)."""
    size = pending.get("size_usd") or POSITION_SIZE
    shares = size / entry_actual
    pos = {
        **pending,
        "entry_actual": entry_actual,
        "shares": shares,
        "size_usd": size,
        "stop":  pending["stop_initial"],
        "stop_set_at": now_iso(),     # ab wann dieser Stop gilt (fuer den Low-Check)
        "high_since_entry": entry_actual,
        "trailing_active": False,
        "ladder_step": 0,             # Phase-1: noch keine Trail-Stufe aktiv
        "opened_at": now_iso(),
        "status": "open",
        "current_price": entry_actual,
        "pnl_pct": 0.0,
        "pnl_usd": 0.0,
        "hold_days": 0,
        "source": pending.get("source", "scanner"),
    }
    state["open"].append(pos)
    state["cash"] -= size

    if TRADING_MODE in ("live", "live_dry"):
        try:
            etoro_open_position(pos)
        except GapTooLargeError as e:
            # 2026-07-10 Fix 3: Gap zu gross -> Paper-Rollback, kein eToro-Send.
            log(f"  ROLLBACK paper (gap-gate): {e}")
            state["open"].remove(pos)
            state["cash"] += size
            return False
        except Exception as e:
            log(f"  ERR live-open: {e}")
    return True


# ---------------------------------------------------------------------------
# Open -> Closed (TP / SL / Trailing / Time)
# ---------------------------------------------------------------------------
def _eod_shadow_features(ticker: str, cur: float) -> dict:
    """2026-07-11 AP1 Schritt 1b: EOD-Features fuer Shadow-Logging der EOD->SWING-
    Konvertierung. Faellt bei Fetch-Fehler leise auf {} zurueck (Logging darf die
    Konvertierung nie blockieren). ~1 Call pro konvertierendem Ticker pro Tag."""
    try:
        import yfinance as yf
        tdf = yf.download(ticker, period="1d", interval="5m",
                          progress=False, auto_adjust=True)
        h = tdf["High"].dropna(); l = tdf["Low"].dropna(); c = tdf["Close"].dropna()
        v = tdf["Volume"].dropna()
        if len(c) < 4:
            return {}
        hi, lo = float(h.max()), float(l.min())
        rng = hi - lo
        typical = (h + l + c) / 3
        vwap = float((typical * v).sum() / v.sum()) if float(v.sum()) > 0 else cur
        return {
            "range_pos_eod": round((cur - lo) / rng, 3) if rng > 0 else 0.5,
            "above_vwap_eod": bool(cur >= vwap),
            "dist_to_day_low_pct": round((cur / lo - 1) * 100, 2) if lo > 0 else None,
        }
    except Exception:
        return {}


def update_open_positions(state: dict, dry_run: bool = False, allow_stagnation: bool = True,
                          market_open: bool = True) -> list:
    """Refresh prices, manage trailing, close if TP/SL/time hit.
    allow_stagnation: Stagnation-Exit nur wenn ein Ersatz in der Pipeline ist (2026-06-23).
    Sonst flache Position halten statt Slot leeren -> Cash idle."""
    if not state["open"]:
        return []

    events = []
    tickers = list({p["ticker"] for p in state["open"]})
    prices = batch_prices(tickers)
    # Ein Download fuer beide Seiten (frueher zwei Abrufe derselben 1-Min-Bars).
    high_ser, lows = get_today_hl(tickers)
    # v8-Fallback nur noch fuer die Ticker ohne Serie — dort gilt der alte, ungefensterte Pfad.
    # Bei ausgeschaltetem Flag (Rollback) braucht JEDER Ticker wieder das ungefensterte
    # Tages-High, sonst faellt der Rollback-Pfad faelschlich auf cur zurueck.
    _gaps = [t for t in tickers if t not in high_ser] if HIGH_CHECK_SINCE_ENTRY else tickers
    highs = get_today_high(_gaps) if _gaps else {}

    still_open = []
    for p in state["open"]:
        cur = prices.get(p["ticker"])
        if cur is None:
            log(f"  no price for {p['ticker']} — keeping open")
            still_open.append(p)
            continue

        # Tageshoch NUR ab dem Einstieg (s. HIGH_CHECK_SINCE_ENTRY). Drei Faelle:
        #   Serie da + Bars seit Einstieg -> gefenstertes Hoch (der Normalfall)
        #   Serie da, aber noch keine Bar -> cur (gerade erst eroeffnet; NICHT das Tages-High,
        #                                   sonst waere der Bug ueber die Hintertuer zurueck)
        #   keine Serie                   -> alter Pfad ueber get_today_high
        _hs = high_ser.get(p["ticker"])
        if _hs is not None and HIGH_CHECK_SINCE_ENTRY:
            high = _high_since(_hs, p.get("opened_at"))
            if high is None:
                high = cur
        else:
            high = highs.get(p["ticker"], cur)

        # Migration fuer Positionen von vor dem 24.08.-Deploy: ohne bekannten Zeitpunkt des
        # Stop-Setzens koennte ein Tief von VOR einer heute schon gelaufenen Ladder-Stufe
        # ruecklaufend ausloesen. Einmalig auf jetzt setzen — kostet einen Run Blindheit,
        # verhindert dafuer jeden falschen Exit beim Umstellen.
        p.setdefault("stop_set_at", now_iso())

        def _stop_hit(stop_level: float, _p=p, _cur=cur) -> bool:
            """True wenn der Stop beruehrt wurde — per Snapshot ODER per Tief.

            Das Tief wird BEWUSST erst beim Aufruf geholt und immer gegen das AKTUELLE
            `stop_set_at` gefenstert: zieht die Trailing-Ladder den Stop in genau diesem
            Run hoch, darf ein Tief von vorhin ihn nicht ruecklaufend ausloesen.
            None vom Tief = keine Aussage -> nur cur zaehlt (konservativ, kein Exit).
            """
            if _cur <= stop_level:
                return True
            if not STOP_CHECK_USE_LOW:
                return False
            lo = _low_since(lows.get(_p["ticker"]), _p.get("stop_set_at"))
            return lo is not None and lo <= stop_level

        entry = p["entry_actual"]

        # === Intraday-Catcher: eigene Exit-Logik (TP/SL/EOD), KEIN Ladder/Stagnation/Time ===
        # 2026-07-11 AP1: rescued Positionen (EOD->SWING) laufen NICHT mehr hier rein —
        # source bleibt jetzt wahrheitsgemaess "intraday_momentum", Flag trennt die Phasen.
        if p.get("source") == "intraday_momentum" and not p.get("intraday_rescued"):
            high_i = high if high is not None else cur
            i_reason, i_px = None, cur
            if high_i >= p["target"]:
                i_reason, i_px = "Intraday TP", p["target"]
            elif _stop_hit(p["stop"]):
                i_reason, i_px = "Intraday Stop", p["stop"]
            elif _is_intraday_eod() and market_open:   # EOD-Rescue nur an echten Handelstagen
                # EOD->SWING (2026-06-26, User-Wunsch): KEIN hartes Banken mehr am EOD.
                # ALLE ueberlebenden Intraday (gruen UND rot) -> Momentum-Swing, laufen lassen.
                # Die Trailing-Ladder bankt erst bei ECHTEN Gewinnen (nicht am willkuerlichen
                # EOD-Glockenschlag). Gute Gewinne (+5%) sind tagsueber eh schon als Intraday-TP
                # rausgegangen. Stop differenziert: GRUEN -> Breakeven (Gewinn schuetzen, kein
                # Gewinner-wird-Verlust), ROT -> -4% (Raum zum Erholen).
                pnl_now = (cur - entry) / entry * 100
                # 2026-07-22 Above-VWAP-Gate: Shadow-Features VOR der Entscheidung holen.
                shadow = _eod_shadow_features(p["ticker"], cur)
                # Nur rescuen wenn ueber VWAP (Staerke). Explizit False (nicht None/unbekannt)
                # -> stattdessen bei EOD schliessen (flacher Bleeder wird nicht zum Swing).
                if RESCUE_REQUIRE_ABOVE_VWAP and shadow.get("above_vwap_eod") is False:
                    i_reason, i_px = "Intraday Close (EOD, below VWAP)", cur
                    events.append({
                        "event": "eod_close_below_vwap", "id": p["id"], "ts": now_iso(),
                        "ticker": p["ticker"], "pnl_pct": round(pnl_now, 2), **shadow,
                    })
                    log(f"  EOD-CLOSE (unter VWAP, kein Rescue): {p['ticker']} "
                        f"({pnl_now:+.1f}%) @ ${cur:.2f}")
                    # faellt unten in den if i_reason-Block -> close_position
                elif RESCUE_REQUIRE_GREEN and pnl_now < 0:
                    # 2026-08-20: ROTER Zweig abgeschafft. Messung ueber alle 33 geretteten
                    # Intraday-Plays: GRUEN (n=20, Breakeven-Stop) verdient +29.28% — der
                    # Breakeven ist dort nachweislich OPTIMAL (jede Lockerung auf -1/-2/-3/-4%
                    # verschlechtert). ROT (n=13, -4% "Raum zum Erholen") kostet -30.00% und
                    # frisst damit exakt den gruenen Gewinn auf -> das war die Ursache der in
                    # BACKLOG #16 dokumentierten Rescue-Bilanz von -1.01pp.
                    # Realistisch nachgerechnet (inkl. WULF-Guard, Stop nie ueber dem Kurs):
                    #   -4% Raum (heute) -30.00% | -1% -13.68% | -2% -12.18% | EOD-Close -9.64%
                    # Jede Verengung hilft, Schliessen am meisten (+20.4pp, in 10 von 13 Faellen
                    # besser). Inhaltlich konsequent: ein Intraday-Play, das bis zum Abend nicht
                    # funktioniert hat, ist ein gescheitertes Setup — die Uebernacht-Erholungs-
                    # Option kostet mehr als sie bringt, genau wie beim VWAP-Gate.
                    # Rescue also nur noch fuer: ueber VWAP UND gruen.
                    i_reason, i_px = "Intraday Close (EOD, rot)", cur
                    events.append({
                        "event": "eod_close_red", "id": p["id"], "ts": now_iso(),
                        "ticker": p["ticker"], "pnl_pct": round(pnl_now, 2), **shadow,
                    })
                    log(f"  EOD-CLOSE (rot, kein Rescue): {p['ticker']} "
                        f"({pnl_now:+.1f}%) @ ${cur:.2f}")
                elif 0 <= pnl_now < RESCUE_MIN_PNL_PCT:
                    # 2026-08-28: hauchduenn gruene werden nicht mehr gerettet, s. Konstante.
                    # Bewusst auf 0 <= pnl_now begrenzt, damit ein Rollback von
                    # RESCUE_REQUIRE_GREEN=False weiterhin sauber in den -4%-Zweig laeuft.
                    i_reason, i_px = "Intraday Close (EOD, zu duenn)", cur
                    events.append({
                        "event": "eod_close_thin", "id": p["id"], "ts": now_iso(),
                        "ticker": p["ticker"], "pnl_pct": round(pnl_now, 2),
                        "threshold_pct": RESCUE_MIN_PNL_PCT, **shadow,
                    })
                    log(f"  EOD-CLOSE (nur {pnl_now:+.2f}%, unter {RESCUE_MIN_PNL_PCT:.1f}% — "
                        f"kein Rescue): {p['ticker']} @ ${cur:.2f}")
                else:
                    # 2026-07-11 AP1 Schritt 2: source-Rewrite ENTFERNT. source bleibt
                    # "intraday_momentum" (ehrliche Attribution), intraday_rescued=True ist
                    # der Phasen-Anker. setup=MOMENTUM bleibt (Management-Logik).
                    # G3-Tagestief-Stop wurde retro-simuliert und VERWORFEN (Bleeder nur
                    # +0.35pp statt geforderter +1.5pp — Tagestief lag zu nah am -4%-Level).
                    # Der -4%-Stop ist der nachgewiesene Preis der Runner-Option (PAY +18%).
                    p["setup"]  = "MOMENTUM"
                    p["target"] = round(entry * (1 + MOMENTUM_TP_PCT), 2)
                    # Ab 2026-08-20 erreicht bei RESCUE_REQUIRE_GREEN=True nur noch GRUEN diesen
                    # Zweig (rot wird oben geschlossen). Breakeven ist dort gemessen OPTIMAL —
                    # nicht lockern. Der -4%-Zweig bleibt fuer den Rollback (Flag auf False).
                    if pnl_now >= 0:
                        p["stop"] = round(max(p.get("stop", 0) or 0, entry), 2)   # mind. Breakeven
                        _mode = "gruen->Breakeven"
                    else:
                        p["stop"] = round(entry * (1 - MOMENTUM_SL_PCT), 2)        # -4% (nur Rollback)
                        _mode = "rot->-4%"
                    # Der Rescue setzt einen NEUEN Stop (Breakeven bzw. -4%) — ab jetzt zaehlen
                    # fuer den Low-Check nur noch Tiefs nach diesem Moment, nicht der Verlauf
                    # des Intraday-Tages davor.
                    p["stop_set_at"] = now_iso()
                    p["intraday_rescued"] = True
                    # Trailing-Ladder-Felder sicherstellen (Intraday-Pos hat sie evtl. nicht) ->
                    # sonst KeyError beim naechsten Run in der Ladder.
                    p.setdefault("ladder_step", 0)
                    p["high_since_entry"] = max(p.get("high_since_entry") or entry, cur, high or cur)
                    # Shadow oben schon geholt (Above-VWAP-Gate). intraday_to_swing loggt es mit;
                    # bei n>=15 pruefen ob range_pos_eod<0.4 Turner von Bleedern trennt (#16).
                    events.append({
                        "event": "intraday_to_swing", "id": p["id"], "ts": now_iso(),
                        "ticker": p["ticker"], "pnl_pct": round(pnl_now, 2),
                        "new_stop": p["stop"], "mode": _mode,
                        "high_since_entry_pct": round((p["high_since_entry"] / entry - 1) * 100, 2),
                        **shadow,
                    })
                    log(f"  EOD->SWING: {p['ticker']} ({pnl_now:+.1f}%, {_mode}) "
                        f"Stop ${p['stop']:.2f}, Target ${p['target']:.2f}, Trailing aktiv")
                    # 2026-07-15 Fix (WBD-Bug): Rescue aendert Paper-SL (BE/-4%) + neuen TP —
                    # MUSS zu eToro gepusht werden, sonst laeuft eToro mit dem alten Intraday-SL
                    # (-3%) weiter und schliesst divergent (WBD: eToro 26.60 vs Paper-Stop 26.26).
                    if TRADING_MODE in ("live", "live_dry"):
                        try: etoro_update_sl_tp(p)
                        except Exception as e: log(f"  ERR live-rescue-sl: {e}")
                    i_reason = None   # NICHT schliessen — faellt durch zu still_open
            if i_reason:
                if not dry_run:
                    close_position(state, p, i_px, i_reason)
                events.append({
                    "event": "close", "id": p["id"], "ts": now_iso(),
                    "ticker": p["ticker"], "exit_price": i_px, "reason": i_reason,
                    "pnl_pct": (i_px - entry) / entry * 100,
                })
                log(f"  CLOSE: {p['ticker']} @ ${i_px:.2f} ({i_reason}, "
                    f"{(i_px - entry) / entry * 100:+.2f}%)")
                continue
            p["current_price"] = cur
            p["pnl_pct"] = (cur - entry) / entry * 100
            p["pnl_usd"] = p["size_usd"] * p["pnl_pct"] / 100
            still_open.append(p)
            continue

        # === ApexScan 2: nur Notbremse und Zeit — KEIN Ziel, KEIN Trailing, KEINE Stagnation ===
        if p.get("source") == "scan2":
            reason = scan2_exit_reason(p, _stop_hit(p["stop"]), market_open, _ny_now())
            p["hold_trading_days"] = len(p.get("sessions", []))
            try:
                p["hold_days"] = (datetime.now(timezone.utc) -
                                  datetime.fromisoformat(p["opened_at"].replace("Z", "+00:00"))).days
            except Exception:
                pass
            p["high_since_entry"] = max(p.get("high_since_entry") or entry, high or cur)
            p["current_price"] = cur
            p["pnl_pct"] = (cur - entry) / entry * 100
            p["pnl_usd"] = p["size_usd"] * p["pnl_pct"] / 100
            if not reason:
                still_open.append(p)
                continue
            # Notbremse: bei Kursluecke unter den Stop zaehlt der echte, schlechtere Kurs
            px = min(cur, p["stop"]) if reason.startswith("Stop") else cur
            if not dry_run:
                close_position(state, p, px, reason)
            events.append({"event": "close", "id": p["id"], "ts": now_iso(), "ticker": p["ticker"],
                           "exit_price": px, "reason": reason, "pnl_pct": (px - entry) / entry * 100})
            log(f"  CLOSE: {p['ticker']} @ ${px:.2f} ({reason}, {(px - entry) / entry * 100:+.2f}%)")
            continue

        # Update high-since-entry (use today's high if available)
        if high is not None and high > p.get("high_since_entry", entry):
            p["high_since_entry"] = high

        # === Trailing-Ladder (Phase 1) — progressive Stufen ===
        # ladder_step: 0 = noch nicht aktiviert, 1/2/3 = Stufe erreicht
        current_step = int(p.get("ladder_step", 0))
        high_se = p["high_since_entry"]
        # Momentum-Namen nutzen die Momentum-Ladder (laufen lassen statt hartem +6%-Cut)
        # 2026-07-11 AP1: rescued Intradays behalten Momentum-Management (wie vor dem Fix)
        _is_momo_mgmt = p.get("source") == "momentum_filler" or p.get("intraday_rescued")
        _ladder = MOMENTUM_TRAIL_LADDER if _is_momo_mgmt else TRAIL_LADDER
        # Pruefe ob naechste Stufe erreicht ist
        for step_idx, (trigger_mult, sl_mult) in enumerate(_ladder, start=1):
            if step_idx <= current_step:
                continue   # diese Stufe ist schon aktiv
            if high_se >= entry * trigger_mult:
                new_stop = entry * sl_mult
                # 2026-07-10 Fix (WULF-Bug): SL nie ueber current setzen, sonst Sofort-Trigger.
                # Bei Reverse-Gap (Fix-A rebase auf ask < signal-entry) konnte SL > cur werden.
                new_stop = min(new_stop, cur * 0.995)
                old_stop = p["stop"]
                p["stop"] = max(old_stop, new_stop)   # niemals nach unten
                if p["stop"] != old_stop:
                    p["stop_set_at"] = now_iso()      # Low-Check erst ab jetzt
                p["ladder_step"] = step_idx
                p["trailing_active"] = True
                p["trailing_activated_at"] = p.get("trailing_activated_at") or now_iso()
                events.append({
                    "event": "trailing_activated", "id": p["id"], "ts": now_iso(),
                    "ticker": p["ticker"], "old_stop": old_stop, "new_stop": p["stop"],
                    "high": high_se, "ladder_step": step_idx,
                })
                log(f"  trailing step {step_idx}: {p['ticker']} SL ${old_stop:.2f} -> ${p['stop']:.2f}")
                current_step = step_idx
                if TRADING_MODE in ("live", "live_dry"):
                    try: etoro_update_sl_tp(p)
                    except Exception as e: log(f"  ERR live-trail: {e}")
            else:
                break   # naechste Stufe nicht erreicht -> abbrechen

        # === Continuous Trail fuer Momentum-Runner NACH Ladder-Ende (2026-07-03) ===
        # Ab +15% (Ladder ausgereizt) uebernimmt eine kontinuierliche Formel: SL = high*(1-6%).
        # Verhindert Cap bei +11.5% wenn Runner weiter laufen. Nur Momentum, nur wenn Ladder-Ende.
        if (_is_momo_mgmt and current_step >= len(MOMENTUM_TRAIL_LADDER)
                and high_se >= entry * MOMENTUM_TRAIL_LADDER[-1][0]):
            new_stop_rounded = round(high_se * (1 - MOMENTUM_TRAIL_GIVEBACK), 2)
            # 2026-07-07 Fix: Vergleich auf GERUNDETEM Wert (sonst Endlos-Spam: 27.1848>27.18
            # ist True, aber round(...,2)=27.18 = alter Wert. PAY spammte 65 Events in 24h).
            # 2026-07-10 Fix (WULF-Bug): SL nie ueber current setzen.
            new_stop_rounded = min(new_stop_rounded, round(cur * 0.995, 2))
            if new_stop_rounded > p["stop"]:
                old_stop = p["stop"]
                p["stop"] = new_stop_rounded
                p["stop_set_at"] = now_iso()          # Low-Check erst ab jetzt
                events.append({
                    "event": "trailing_continuous", "id": p["id"], "ts": now_iso(),
                    "ticker": p["ticker"], "old_stop": old_stop, "new_stop": p["stop"],
                    "high": high_se, "gain_pct": round((high_se/entry-1)*100, 1),
                })
                if TRADING_MODE in ("live", "live_dry"):
                    try: etoro_update_sl_tp(p)
                    except Exception as e: log(f"  ERR live-trail-cont: {e}")
                log(f"  trailing continuous: {p['ticker']} SL ${old_stop:.2f} -> ${p['stop']:.2f} "
                    f"(High ${high_se:.2f} = +{(high_se/entry-1)*100:.1f}%)")

        # === Hold-Days berechnen (fuer Stagnation + Time-Exit) ===
        # hold       = Kalendertage (Time-Exit, unveraendert)
        # hold_trade = Handelstage Mo-Fr (Stagnation, Fix 2026-06-23: ohne Wochenende)
        try:
            opened_str = p["opened_at"].replace("Z", "+00:00")
            opened = datetime.fromisoformat(opened_str)
            hold = (datetime.now(timezone.utc) - opened).days
            p["hold_days"] = hold
        except Exception:
            hold = p.get("hold_days", 0)
        hold_trade = trading_days_held(p.get("opened_at", ""))
        p["hold_trading_days"] = hold_trade

        is_momentum = _is_momo_mgmt

        # === Exit checks (Reihenfolge: TP > SL > Stagnation > Time) ===
        exit_reason = None
        exit_price = cur

        # Momentum: KEIN harter TP — ausbrechen lassen, die Momentum-Trail-Ladder sichert
        # progressiv Gewinn (Step 1 ab +6%). Normale Setups behalten den harten TP.
        if (not is_momentum) and high is not None and high >= p["target"]:
            exit_reason = "Take Profit"
            exit_price = p["target"]
        elif _stop_hit(p["stop"]):
            exit_reason = "Stop Loss" + (" (Trailing)" if p.get("trailing_active") else "")
            exit_price = p["stop"]
        else:
            # Stagnations-Exit: ab Tag 5 (HANDELSTAGE) mit flachem PnL (-2 % bis +2 %)
            # NUR wenn ein Ersatz in der Pipeline ist (allow_stagnation) — sonst flache
            # Position halten statt Slot fuer nichts zu leeren (2026-06-23 User-Wunsch).
            pnl_pct = (cur - entry) / entry * 100
            # Automatische Exits (Stagnation/Time) NUR bei offenem Markt — sonst entscheiden wir
            # auf stalem yfinance-Preis und wuerden Live-Close-Orders auf falscher Basis senden
            # (2026-07-03 nach AYI-Feiertags-Stagnation). TP/SL bleiben aktiv (preis-getriggert).
            if not market_open:
                pass   # keine automatischen Exits am Feiertag/WE
            elif (allow_stagnation and hold_trade >= STAGNATION_DAYS and
                  STAGNATION_PNL_MIN <= pnl_pct <= STAGNATION_PNL_MAX):
                exit_reason = "Stagnation Exit"
                exit_price = cur
            else:
                # Time-Exit nach setup-spezifischem Hold-Limit (Kalendertage).
                # Momentum-Runner mit aktivem Trailing NICHT zwangsschliessen — laufen lassen,
                # der Trailing-Stop entscheidet (2026-06-23).
                hold_limit = hold_days_for(p.get("setup", ""))
                if hold >= hold_limit and not (is_momentum and p.get("trailing_active")):
                    exit_reason = "Time Exit"
                    exit_price = cur

        if exit_reason:
            if not dry_run:
                close_position(state, p, exit_price, exit_reason)
            events.append({
                "event": "close", "id": p["id"], "ts": now_iso(),
                "ticker": p["ticker"], "exit_price": exit_price,
                "reason": exit_reason, "pnl_pct": (exit_price - entry) / entry * 100,
            })
            log(f"  CLOSE: {p['ticker']} @ ${exit_price:.2f} ({exit_reason}, "
                f"{(exit_price - entry) / entry * 100:+.2f}%)")
            continue

        # Still open: refresh live PnL
        p["current_price"] = cur
        p["pnl_pct"] = (cur - entry) / entry * 100
        p["pnl_usd"] = p["size_usd"] * p["pnl_pct"] / 100
        still_open.append(p)

    state["open"] = still_open
    return events


def close_position(state: dict, pos: dict, exit_price: float, reason: str):
    entry = pos["entry_actual"]
    pnl_pct = (exit_price - entry) / entry * 100
    pnl_usd = pos["size_usd"] * pnl_pct / 100
    closed = {
        **pos,
        "exit_price": exit_price,
        "exit_reason": reason,
        "closed_at": now_iso(),
        "pnl_pct": pnl_pct,
        "pnl_usd": pnl_usd,
        "status": "closed",
    }
    state["closed"].append(closed)
    # Cash flow: return position size + pnl
    state["cash"] += pos["size_usd"] + pnl_usd

    if TRADING_MODE in ("live", "live_dry"):
        try:
            etoro_close_position(pos, exit_price, reason)
        except Exception as e:
            log(f"  ERR live-close: {e}")


# ---------------------------------------------------------------------------
# Stats recompute
# ---------------------------------------------------------------------------
def recompute_stats(state: dict):
    closed = state["closed"]
    open_pos = state["open"]
    wins = sum(1 for c in closed if c.get("pnl_pct", 0) > 0)
    losses = sum(1 for c in closed if c.get("pnl_pct", 0) <= 0)
    pnl_real = sum(c.get("pnl_usd", 0) for c in closed)
    pnl_unr  = sum(p.get("pnl_usd", 0) for p in open_pos)
    state["stats"] = {
        "trading_mode":   TRADING_MODE,
        "etoro_env":      ETORO_ENV,
        "etoro_mirror":   SCAN2_ENABLED and TRADING_MODE == "paper",   # Dashboard-Anzeige
        "total_trades":   len(closed),
        "open_trades":    len(open_pos),
        "wins":           wins,
        "losses":         losses,
        "win_rate":       (wins / len(closed) * 100) if closed else 0.0,
        "pnl_realized":   pnl_real,
        "pnl_unrealized": pnl_unr,
        "equity":         state["cash"] + state.get("other_value", 0) + sum(p["size_usd"] + p.get("pnl_usd", 0)
                                              for p in open_pos),
    }


# ---------------------------------------------------------------------------
# eToro stubs (live mode)
# ---------------------------------------------------------------------------
def _append_etoro_event(evt: dict):
    """Haengt Event an apex_etoro_events.json — separater Stream fuer Dashboard-eToro-Tab.
    Immer mit mode/env/dry_run gestempelt, damit klar ist ob live_dry oder echt live."""
    try:
        log_data = load_json(ETORO_LOG_FILE, default=[]) or []
        evt = {**evt, "ts": now_iso(), "mode": TRADING_MODE, "env": ETORO_ENV,
               "dry_run": (TRADING_MODE == "live_dry")}
        log_data.append(evt)
        # Rolling window: max 500 Events behalten (sonst waechst die Datei ins Endlose)
        if len(log_data) > 500: log_data = log_data[-500:]
        save_json(ETORO_LOG_FILE, log_data)
    except Exception as e:
        log(f"  [eToro-log] append fail: {e}")


def _etoro_client():
    """Lazy-Init des eToro-Clients. dry_run=True bei TRADING_MODE=live_dry (logged only)."""
    from etoro_client import EToroClient
    return EToroClient(
        api_key=ETORO_API_KEY, user_key=ETORO_USER_KEY, env=ETORO_ENV,
        dry_run=(TRADING_MODE == "live_dry"),
    )


class GapTooLargeError(Exception):
    """2026-07-10 Fix 3: geworfen wenn Gap yfinance-Signal vs eToro-Ask > 3%.
    Caller in open_position() macht Paper-Rollback (aus state.open entfernen + Cash refund)."""


def etoro_open_position(pos: dict):
    """Sendet eine echte Market-Order an eToro (oder loggt bei live_dry).
    Speichert orderId + instrumentId zurueck ins pos-dict fuer spaeteres close/update.
    2026-07-08 Fix A: holt echten eToro-Ask VOR Order-Submit und rebased entry/SL/TP
    darauf. Ohne den Fix hatten wir 0.3-0.6% Divergenz Paper<->Live (yfinance vs Ask)."""
    if not (ETORO_API_KEY and ETORO_USER_KEY):
        raise RuntimeError("ETORO_API_KEY / ETORO_USER_KEY missing")
    c = _etoro_client()
    tk = pos["ticker"]
    iid = c.resolve_ticker(tk)
    if not iid:
        log(f"  [eToro] ticker {tk} nicht aufgeloest — skip"); return
    # Fix A: echten Ask holen und Position darauf rebasen
    yf_entry = float(pos.get("entry_actual") or 0)
    sl_pct   = (float(pos.get("stop") or 0)   / yf_entry - 1) if yf_entry else 0
    tp_pct   = (float(pos.get("target") or 0) / yf_entry - 1) if yf_entry else 0
    try:
        rr = c.get_rates([iid])
        rates = rr.get("rates", []) if isinstance(rr, dict) else []
        ask = float(rates[0].get("ask")) if rates else None
    except Exception as e:
        log(f"  [eToro] rates fetch fail: {e} — fallback yfinance-entry"); ask = None
    if ask and ask > 0 and yf_entry > 0:
        drift_pct = (ask / yf_entry - 1) * 100
        # 2026-07-10 GAP-GATE (Fix 3): skip Chase (LW/PENG-Muster, +Gap) UND Reverse-Gap
        # (WULF-Muster, -Gap). Bei |drift|>3% ist das Setup nicht mehr das, was der
        # Scanner gesehen hat — Order NICHT senden, paper-side rollback.
        if abs(drift_pct) > 3.0:
            log(f"  [eToro] {tk} GAP-GATE skip: ask ${ask:.2f} vs yfinance ${yf_entry:.2f} "
                f"({drift_pct:+.2f}%) — Setup drifted, order not sent")
            raise GapTooLargeError(f"{tk}: {drift_pct:+.2f}% gap exceeds 3%")
        # Rebase
        pos["entry_actual"]      = ask
        pos["shares"]            = pos["size_usd"] / ask
        pos["stop"]              = round(ask * (1 + sl_pct), 2)
        pos["target"]            = round(ask * (1 + tp_pct), 2)
        pos["current_price"]     = ask
        pos["high_since_entry"]  = ask
        pos["yfinance_entry"]    = yf_entry   # trail zum Debuggen
        pos["etoro_ask_at_open"] = ask
        log(f"  [eToro] {tk} rebased: yfinance ${yf_entry:.2f} -> ask ${ask:.2f} "
            f"({drift_pct:+.2f}%) | new SL ${pos['stop']:.2f} TP ${pos['target']:.2f}")
    r = c.open_position(iid, pos["size_usd"], "Buy",
                        stop_loss=pos["stop"], take_profit=pos["target"])
    pos["etoro_instrument_id"] = iid
    pos["etoro_order_id"]      = r.get("orderId") if isinstance(r, dict) else None
    pos["etoro_reference_id"]  = r.get("referenceId") if isinstance(r, dict) else None
    # 2026-07-08: volle Response mitloggen (Debug-Trail fuer order_dropped-Faelle wie AVNT).
    pos["etoro_open_response"] = r if isinstance(r, dict) else str(r)
    log(f"  [eToro] {tk} ({iid}) OPEN sent ${pos['size_usd']:.0f} "
        f"SL ${pos['stop']:.2f} TP ${pos['target']:.2f} -> orderId {pos.get('etoro_order_id')}")
    _append_etoro_event({
        "event": "open", "ticker": tk, "instrument_id": iid,
        "size_usd": pos["size_usd"], "stop": pos["stop"], "target": pos["target"],
        "setup": pos.get("setup"), "source": pos.get("source"),
        "order_id": pos.get("etoro_order_id"),
        "response": r if isinstance(r, dict) else str(r),
    })


def etoro_close_position(pos: dict, exit_price: float, reason: str):
    """Schliesst die eToro-Position via orderId."""
    if not (ETORO_API_KEY and ETORO_USER_KEY):
        raise RuntimeError("ETORO_API_KEY / ETORO_USER_KEY missing")
    oid = pos.get("etoro_position_id") or pos.get("etoro_order_id")
    if not oid:
        # 2026-07-08: silent skip fuer alte Paper-Positions (vor Live-Ära) — kein Event-Spam
        # im eToro-Log. Nur log-Zeile fuer Nachvollziehbarkeit.
        log(f"  [eToro] {pos['ticker']} keine orderId -> skip close (Paper-Alt)")
        return
    c = _etoro_client()
    r = c.close_position(oid)
    log(f"  [eToro] {pos['ticker']} CLOSE ({reason}) sent -> {r}")
    _append_etoro_event({
        "event": "close", "ticker": pos["ticker"], "reason": reason,
        "exit_price": exit_price, "order_id": oid,
    })


def etoro_update_sl_tp(pos: dict):
    """Zieht Trailing-Stop bei eToro nach — pro Cron-Run bei jedem Ladder/Continuous-Step."""
    if TRADING_MODE not in ("live", "live_dry"): return
    if not (ETORO_API_KEY and ETORO_USER_KEY): return
    # 2026-07-29: Update-Endpoint braucht die eToro-positionID (nicht orderID). Ist sie noch
    # nicht gesynct (frisch geoeffnet), skippen — der naechste Run nach sync_etoro_positions
    # hat sie. Vorher wurde faelschlich order_id genommen -> 404.
    pid = pos.get("etoro_position_id")
    if not pid:
        log(f"  [eToro] {pos['ticker']} SL-Update skip (position_id noch nicht gesynct)")
        return
    try:
        _etoro_client().update_sl_tp(pid, stop_loss=pos["stop"], take_profit=pos["target"])
        log(f"  [eToro] {pos['ticker']} SL nachgezogen -> ${pos['stop']:.2f}")
        _append_etoro_event({
            "event": "update_sl_tp", "ticker": pos["ticker"], "order_id": oid,
            "stop": pos["stop"], "target": pos["target"],
        })
    except Exception as e:
        log(f"  [eToro] update_sl_tp fail: {e}")


def sync_etoro_positions(state: dict):
    """Holt echte eToro-Positionsdaten und mergt sie in state["open"].
    Speichert echte openRate/positionID/currentRate als etoro_open_rate/etoro_position_id/etoro_current_rate.
    Wird bei jedem Run aufgerufen — Order->Position-Uebergang wird so automatisch erfasst."""
    if TRADING_MODE not in ("live", "live_dry"): return
    if not (ETORO_API_KEY and ETORO_USER_KEY): return
    positions_with_oid = [p for p in state.get("open", []) if p.get("etoro_order_id")]
    # 2026-07-16 (RHI-Bug): Backfill-Kandidaten = im Paper GESCHLOSSENE Live-Trades ohne
    # eToro-Close-Daten. Race: wenn die Paper-Exit-Bedingung im selben Run feuert, in dem
    # eToro schon geschlossen hat (Portfolio-API hinkt ~3min nach), gewinnt Paper das Rennen
    # -> etoro_close_rate/net bleiben leer + kein Event, und der Sync schaut nie wieder hin.
    # RHI 07-16: Paper buchte +13.01% (theoret. Target 40.40), real +13.2% (Fill 40.45 ueber
    # TP 40.37, netP $6.60 statt $6.50). Nur die letzten 7 Tage (History-Fetch begrenzen).
    from datetime import timedelta as _td_bf
    _bf_cutoff = (datetime.now(timezone.utc) - _td_bf(days=7)).strftime("%Y-%m-%d")
    backfill_needed = [c for c in state.get("closed", [])
                       if c.get("etoro_order_id") and not c.get("etoro_close_rate")
                       and str(c.get("closed_at", ""))[:10] >= _bf_cutoff]
    if not positions_with_oid and not backfill_needed: return
    try:
        c = _etoro_client()
        r = c.get_balance()
        cp = r.get("clientPortfolio", {}) if isinstance(r, dict) else {}
        etoro_positions = cp.get("positions", [])
        # Index by orderID: der ist bei eToro Position UND Order konsistent
        by_order = {int(p.get("orderID", 0)): p for p in etoro_positions if p.get("orderID")}
        pending_by_order = {int(o.get("orderID", 0)): o for o in cp.get("ordersForOpen", []) if o.get("orderID")}
        synced = 0
        unresolved = []   # nicht in positions & nicht in pending -> muessen wir in history nachschauen
        for pos in positions_with_oid:
            oid = int(pos.get("etoro_order_id", 0))
            ep = by_order.get(oid)
            if ep:
                pos["etoro_position_id"]  = ep.get("positionID")
                pos["etoro_open_rate"]    = ep.get("openRate")
                pos["etoro_current_rate"] = ep.get("openRate")
                pos["etoro_units"]        = ep.get("units")
                pos["etoro_open_date"]    = ep.get("openDateTime")
                synced += 1
                # 2026-07-29 Self-Healing SL-Reconcile: eToros stopLossRate mit dem Paper-Stop
                # abgleichen. Faengt jeden verschluckten/async-fehlgeschlagenen Trailing-Push
                # (update_sl_tp gibt 202, Verarbeitung ist async -> hier beim naechsten Run
                # pruefen ob der SL WIRKLICH sitzt). Kein Extra-API-Call: stopLossRate steckt
                # schon in der Portfolio-Response. Verhindert dass wir still auf den langsamen
                # 5-Min-Paper-Close zurueckfallen (MMM-Slippage). Toleranz 0.3% (Rundung).
                if SL_RECONCILE_ENABLED and pos.get("etoro_position_id"):
                    e_sl = f(ep.get("stopLossRate"))
                    p_sl = f(pos.get("stop"))
                    if p_sl and e_sl is not None and abs(e_sl - p_sl) / p_sl > 0.003:
                        log(f"  [eToro] {pos['ticker']} SL-DRIFT eToro ${e_sl:.2f} vs Paper "
                            f"${p_sl:.2f} -> re-push")
                        try: etoro_update_sl_tp(pos)
                        except Exception as e: log(f"  [eToro] SL-reconcile fail: {e}")
            elif oid in pending_by_order:
                pos["etoro_status"] = "pending_fill"
            else:
                unresolved.append(pos)

        # History-Lookup fuer unresolved (2026-07-07): unterscheidet echt-geschlossen (TP/SL/user)
        # von order_dropped (nie zustande gekommen). Fuer korrekte Reason im close_position-Call.
        history_by_order = {}
        if unresolved or backfill_needed:
            try:
                # min_date auf frueheste opened_at (unresolved + backfill) mit 2d Puffer
                from datetime import timedelta as _td
                opens = [pos.get("opened_at","") for pos in unresolved if pos.get("opened_at")]
                opens += [c_.get("opened_at","") for c_ in backfill_needed if c_.get("opened_at")]
                if opens:
                    md = min(opens)[:10]
                    md_dt = datetime.fromisoformat(md) - _td(days=2)
                    md = md_dt.strftime("%Y-%m-%d")
                else:
                    md = None
                hist = c.get_history(min_date=md)
                items = hist.get("items", hist) if isinstance(hist, dict) else hist
                if isinstance(items, list):
                    for it in items:
                        history_by_order[int(it.get("orderId", 0))] = it
            except Exception as e:
                log(f"  [eToro] history-lookup fail: {e}")

        phantoms = 0
        for pos in unresolved:
            oid = int(pos.get("etoro_order_id", 0))
            hit = history_by_order.get(oid)
            if hit:
                # Echte geschlossene Position — Reason aus close-vs-SL/TP ableiten
                close_rate = float(hit.get("closeRate") or 0)
                sl_rate    = float(hit.get("stopLossRate") or 0)
                tp_rate    = float(hit.get("takeProfitRate") or 0)
                net_profit = float(hit.get("netProfit") or 0)
                # 2026-07-17: Fallback auf unseren EIGENEN Stop/Target wenn eToro in der
                # History keine stopLossRate/takeProfitRate mitliefert (passiert regelmaessig).
                # Vorher landeten solche Faelle pauschal auf "eToro closed" und verfaelschten
                # die Failure-Mode-Statistik im Learn-Report: PENG (-4.71%) und WULF (-4.17%)
                # schlossen exakt auf dem Stop, standen aber als "eToro closed" im Log.
                # Reihenfolge TP-vor-SL bleibt (TP ist das seltenere Ereignis).
                sl_ref = sl_rate or f(pos.get("stop")) or f(pos.get("stop_initial")) or 0
                tp_ref = tp_rate or f(pos.get("target")) or 0
                if tp_ref and close_rate >= tp_ref * 0.999:
                    reason = "eToro TP"
                elif sl_ref and close_rate <= sl_ref * 1.001:
                    reason = "eToro SL"
                else:
                    reason = "eToro closed"   # wirklich unklar: weder Stop noch Target nah
                pos["etoro_position_id"] = hit.get("positionId")
                pos["etoro_open_rate"]   = hit.get("openRate")
                pos["etoro_close_rate"]  = close_rate
                pos["etoro_net_profit"]  = net_profit
                log(f"  [eToro] {pos['ticker']} HISTORY: {reason} @ ${close_rate:.2f} (netP ${net_profit:+.2f}) — sync als CLOSED")
                _append_etoro_event({
                    "event": "close_from_history", "ticker": pos["ticker"],
                    "order_id": oid, "position_id": pos["etoro_position_id"],
                    "close_rate": close_rate, "net_profit": net_profit, "reason": reason,
                })
                exit_price = close_rate or pos.get("current_price", pos.get("entry_actual", 0))
            else:
                # Wirklich verschwunden (orderId vergeben, aber nie in positions/pending/history)
                # = Order-Reject oder Cancel vor Fill.
                reason = "eToro order_dropped"
                log(f"  [eToro] {pos['ticker']} PHANTOM (order_dropped) — keine History, schliesse im Paper")
                _append_etoro_event({
                    "event": "phantom_close", "ticker": pos["ticker"],
                    "order_id": oid, "reason": "order_dropped",
                })
                exit_price = pos.get("current_price", pos.get("entry_actual", 0))
            try:
                close_position(state, pos, exit_price, reason)
                state["open"] = [q for q in state["open"] if q.get("id") != pos.get("id")]
                phantoms += 1
            except Exception as e:
                log(f"  [eToro] close-from-sync error {pos['ticker']}: {e}")

        # 2026-07-16 (RHI-Bug): Backfill der echten eToro-Close-Daten fuer Trades, die das
        # Paper selbst geschlossen hat bevor der Sync die eToro-Schliessung sah. Korrigiert
        # die Buecher auf die REALITAET (eToro-Fill ist die Wahrheit fuer Live-Trades) und
        # loggt das Event nach, damit es im eToro-Tab erscheint.
        backfilled = 0
        for c_ in backfill_needed:
            oid = int(c_.get("etoro_order_id", 0))
            hit = history_by_order.get(oid)
            if not hit:
                continue   # History hinkt noch -> naechster Run versucht es erneut
            close_rate = float(hit.get("closeRate") or 0)
            if close_rate <= 0:
                continue
            net_profit = float(hit.get("netProfit") or 0)
            sl_rate    = float(hit.get("stopLossRate") or 0)
            tp_rate    = float(hit.get("takeProfitRate") or 0)
            # Fallback (2026-07-31): eToros History liefert oft KEINE stopLoss/takeProfit-
            # Rate -> frueher landete alles pauschal als "eToro closed". Wenn die Rate
            # fehlt, den Close gegen Paper-Target/Stop pruefen und TP/SL ableiten. Das
            # "~" markiert das Label als INFERRED (aus Paper-Levels), nicht eToro-bestaetigt.
            p_tgt = f(c_.get("target"))
            p_stp = f(c_.get("stop"))
            if tp_rate and close_rate >= tp_rate * 0.999:
                real_reason = "eToro TP"
            elif sl_rate and close_rate <= sl_rate * 1.001:
                real_reason = "eToro SL"
            elif p_tgt and close_rate >= p_tgt * 0.997:
                real_reason = "eToro TP~"
            elif p_stp and close_rate <= p_stp * 1.003:
                real_reason = "eToro SL~"
            else:
                real_reason = "eToro closed"
            # PnL aus eToros WAHRHEIT: openRate (echter Fill) + netProfit (echtes Geld
            # inkl. Spread/Fees), nicht aus unserem entry_actual/theoretischem Exit.
            hist_open = f(hit.get("openRate")) or f(c_.get("etoro_open_rate"))
            entry = hist_open or f(c_.get("entry_actual"))
            old_pnl = f(c_.get("pnl_pct"))
            c_["etoro_position_id"] = c_.get("etoro_position_id") or hit.get("positionId")
            c_["etoro_open_rate"]   = c_.get("etoro_open_rate") or hist_open or None
            c_["etoro_close_rate"]  = close_rate
            c_["etoro_net_profit"]  = net_profit
            c_["paper_exit_price"]  = c_.get("exit_price")     # Audit: was das Paper buchte
            c_["paper_exit_reason"] = c_.get("exit_reason")
            c_["paper_pnl_pct"]     = old_pnl
            c_["exit_price"]        = close_rate
            c_["exit_reason"]       = real_reason
            if entry > 0:
                c_["pnl_pct"] = (close_rate / entry - 1) * 100
            if net_profit:
                c_["pnl_usd"] = net_profit          # eToros echtes Geld ist die Wahrheit
            elif entry > 0:
                c_["pnl_usd"] = f(c_.get("size_usd"), 50.0) * c_["pnl_pct"] / 100
            c_["etoro_backfilled_at"] = now_iso()
            _append_etoro_event({
                "event": "close_backfill", "ticker": c_["ticker"], "order_id": oid,
                "position_id": c_.get("etoro_position_id"), "close_rate": close_rate,
                "net_profit": net_profit, "reason": real_reason,
                "paper_had": {"exit_price": c_.get("paper_exit_price"),
                              "reason": c_.get("paper_exit_reason"), "pnl_pct": round(old_pnl, 2)},
            })
            log(f"  [eToro] {c_['ticker']} BACKFILL: {real_reason} @ ${close_rate:.2f} "
                f"(netP ${net_profit:+.2f}) — Paper hatte {old_pnl:+.2f}%, real {c_['pnl_pct']:+.2f}%")
            backfilled += 1

        if synced or phantoms or backfilled:
            log(f"  [eToro] sync: {synced} live · {phantoms} closed via sync/history"
                + (f" · {backfilled} backfilled" if backfilled else ""))
    except Exception as e:
        log(f"  [eToro] sync fail: {e}")


# ---------------------------------------------------------------------------
# Status print
# ---------------------------------------------------------------------------
def print_status(state: dict):
    s = state["stats"]
    log(f"=== {state['mode'].upper()} STATUS ===")
    log(f"Cash:        ${state['cash']:.2f}")
    log(f"Equity:      ${s['equity']:.2f}")
    log(f"Open:        {s['open_trades']} positions")
    log(f"Closed:      {s['total_trades']} trades ({s['wins']}W/{s['losses']}L, "
        f"WR {s.get('win_rate', 0):.1f}%)")
    log(f"PnL real:    ${s['pnl_realized']:+.2f}")
    log(f"PnL unreal:  ${s['pnl_unrealized']:+.2f}")
    log(f"Pending:     {len(state['pending'])}")
    log(f"Expired:     {len(state['expired'])}")
    if state["open"]:
        log("--- OPEN ---")
        for p in state["open"]:
            trail = "T" if p.get("trailing_active") else " "
            log(f"  [{trail}] {p['ticker']:<6} "
                f"entry ${p['entry_actual']:.2f}  cur ${p.get('current_price', 0):.2f}  "
                f"SL ${p['stop']:.2f}  TP ${p['target']:.2f}  "
                f"PnL {p.get('pnl_pct', 0):+.2f}%")
    if state["pending"]:
        log("--- PENDING ---")
        for p in state["pending"]:
            log(f"  {p['ticker']:<6}  buy>=${p['entry']:.2f}  score {p['score']:.0f}  "
                f"signal {p['signal_date']}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_trader(dry_run: bool = False):
    log(f"=== ApexTrader run ({TRADING_MODE.upper()} mode) ===")

    state = load_state()
    state["mode"] = TRADING_MODE
    state["last_updated"] = now_iso()

    all_events = []

    # 0. Manual Overrides anwenden (User/Claude via apex_manual_overrides.json)
    log("step 0: manual overrides")
    events0 = apply_manual_overrides(state, dry_run=dry_run)
    all_events.extend(events0)

    # Replacement-Check (2026-06-23): Stagnation-Exit nur erlauben wenn ein Ersatz in der
    # Pipeline ist (frisches Scanner-Signal ODER Momentum-Kandidat). Sonst flache Position
    # halten statt Slot fuer nichts zu leeren (idle Cash vermeiden, Slots voll halten).
    _sig_preview = load_json(SIGNALS_FILE) or []
    _fresh = select_new_signals(state, _sig_preview)
    _mom = load_momentum_candidates() if LEGACY_TRADES_ENABLED else []
    _s2 = fresh_scan2_signals(state)
    replacement_available = bool(_fresh) or bool(_mom) or bool(_s2)
    log(f"replacement-check: scan2={len(_s2)} fresh-scanner={len(_fresh)} momentum={len(_mom)} "
        f"-> Stagnation {'erlaubt' if replacement_available else 'GESPERRT (Pipeline leer, halten)'}")

    # 1. Update open positions (TP/SL/trailing/time-exit)
    log("step 1: update open positions")
    events1 = update_open_positions(state, dry_run=dry_run,
                                    allow_stagnation=replacement_available,
                                    market_open=market_is_open_now())
    all_events.extend(events1)

    # 1b. eToro-Sync: echte openRate/positionID der Live-Positionen holen (2026-07-06)
    sync_etoro_positions(state)

    # Market-Open-Guard (2026-06-19, verschaerft 2026-06-26): Entries NUR waehrend echter
    # NYSE-Handelszeit (9:30-16:00 ET), nicht nur an Handelstagen. Verhindert Pre-Market-Opens
    # (Cron laeuft ab 13:00 UTC = 9:00 ET). market_is_open_now() kombiniert Tag- + Stunden-Check.
    market_open = market_is_open_now()
    if not market_open:
        log("step 2-3: SKIP (Boerse nicht offen — Feiertag/WE oder ausserhalb 09:30-16:00 ET). Nur Mgmt + Overrides liefen.")

    # 2. Walk pending → trigger if cash + price ok (nur bei offener Boerse)
    if market_open:
        log("step 2: trigger pending")
        events2 = trigger_pending(state, dry_run=dry_run)
        all_events.extend(events2)

    # 3. ApexScan 2: Kontostand aus dem Demo-Konto, dann direkter Kauf nach der Eroeffnung
    demo = SCAN2_ENABLED and TRADING_MODE == "paper" and not dry_run
    account_ok = False
    if demo:
        import apex_etoro_mirror
        account_ok = apex_etoro_mirror.refresh_account(state, log)
    if market_open and (account_ok or dry_run):
        log("step 3: scan2 signals")
        all_events.extend(open_scan2_positions(state, dry_run=dry_run))

    # 3-Demo. Kaeufe/Verkaeufe im Demo-Konto ausfuehren und echte Kurse uebernehmen
    if demo:
        try:
            apex_etoro_mirror.sync(state, market_open, log, _append_etoro_event)
            all_events.extend(settle_demo(state))
            apex_etoro_mirror.refresh_account(state, log)
        except Exception as e:
            log(f"  [Demo] Abgleich uebersprungen: {e}")

    # 3a. Alte Scanner-Signale (BREAKOUT) — aus, solange LEGACY_SCANNER_ENABLED = False
    if market_open and LEGACY_SCANNER_ENABLED:
        log("step 3a: select scanner signals")
        signals = load_json(SIGNALS_FILE) or []
        new_pending = select_new_signals(state, signals)
        if new_pending:
            if not dry_run:
                state["pending"].extend(new_pending)
            for np_ in new_pending:
                all_events.append({
                    "event": "pending_added", "id": np_["id"], "ts": now_iso(),
                    "ticker": np_["ticker"], "signal_date": np_["signal_date"],
                    "score": np_["score"], "source": np_.get("source", "scanner"),
                })
            log(f"  +{len(new_pending)} scanner pending: {[p['ticker'] for p in new_pending]}")
        else:
            log("  no scanner signals")

    # 3b. Momentum-Filler (Fallback): nur wenn SWING-Slots (Option B: max 5) frei.
    # Intraday-Positionen zaehlen NICHT gegen das Swing-Budget.
    # 2026-07-08 C2: Momentum-Filler pausieren im BEARISH-Regime (14d-Daten: WR 30% vs
    # Lifetime 41%). Intraday-Catcher (Step 3c) bleibt an — der haelt sich mit 57% WR
    # auch bearish. Scanner (3a) laeuft weiter, Score-Bucket-Fix ist separates Thema.
    _mkt = load_json(MARKET_FILE) or {}
    market_bearish = str(_mkt.get("mode", "")).upper() == "BEARISH"
    if market_open and market_bearish and LEGACY_TRADES_ENABLED:
        log("step 3b: SKIP momentum fillers — BEARISH regime (historisch WR 30%/14d)")
    if market_open and not market_bearish and LEGACY_TRADES_ENABLED:
        swing_open = sum(1 for p in state["open"] if p.get("source") != "intraday_momentum" or p.get("intraday_rescued"))
        used = swing_open + len(state["pending"])
        free_slots = max(0, SWING_MAX_POSITIONS - used)
        if free_slots > 0:
            log(f"step 3b: momentum fillers (swing free_slots={free_slots}/{SWING_MAX_POSITIONS})")
            mom_pending = select_momentum_fillers(state, free_slots)
            if mom_pending:
                if not dry_run:
                    state["pending"].extend(mom_pending)
                for np_ in mom_pending:
                    all_events.append({
                        "event": "pending_added", "id": np_["id"], "ts": now_iso(),
                        "ticker": np_["ticker"], "signal_date": np_["signal_date"],
                        "score": np_["score"], "source": "momentum_filler",
                    })
                log(f"  +{len(mom_pending)} momentum pending: {[p['ticker'] for p in mom_pending]}")
            else:
                log("  no momentum candidates")
        else:
            log("step 3b: skip momentum (swing-slots voll)")

    # 3c. Intraday-Momentum-Catcher (EXPERIMENT, opt-in INTRADAY_ENABLED) — direkter Market-Entry
    if INTRADAY_ENABLED and market_open and LEGACY_TRADES_ENABLED:
        log("step 3c: intraday momentum catcher")
        intra_events = select_intraday_plays(state, dry_run=dry_run)
        all_events.extend(intra_events)
        if not intra_events:
            log("  no intraday entries")
    elif not INTRADAY_ENABLED:
        log("step 3c: intraday disabled (INTRADAY_ENABLED=0)")

    # 4. Recompute stats
    recompute_stats(state)

    # 4b. Meldungen in den privaten SORA-Chat (nie in den Apex-Chat)
    if demo:
        try:
            notify_private(state, market_open, account_ok)
        except Exception as e:
            log(f"  [Telegram] {e}")

    # 5. Persist
    if not dry_run:
        save_json(POSITIONS_FILE, state)
        # Always ensure trade-log file exists (even empty) for git workflow
        if all_events:
            append_log(all_events)
        elif not TRADE_LOG_FILE.exists():
            save_json(TRADE_LOG_FILE, [])
        log(f"saved: {POSITIONS_FILE.name} ({len(all_events)} events logged)")
    else:
        log(f"[DRY-RUN] would save with {len(all_events)} events")

    print_status(state)
    return state


def reset_state():
    if POSITIONS_FILE.exists():
        POSITIONS_FILE.unlink()
        log(f"deleted {POSITIONS_FILE.name}")
    if TRADE_LOG_FILE.exists():
        TRADE_LOG_FILE.unlink()
        log(f"deleted {TRADE_LOG_FILE.name}")
    log("state reset complete")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="loescht apex_positions.json + apex_trade_log.json")
    ap.add_argument("--dry-run", action="store_true", help="nichts schreiben, nur loggen")
    ap.add_argument("--status", action="store_true", help="aktuellen State anzeigen, kein Run")
    args = ap.parse_args()

    if args.reset:
        reset_state()
        return

    if args.status:
        state = load_state()
        print_status(state)
        return

    try:
        run_trader(dry_run=args.dry_run)
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
