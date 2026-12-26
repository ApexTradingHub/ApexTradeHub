# ApexScan 2 - Entscheidung und Messwerte (26.12.2026)

**Status: Papier-Test. Die Latte fuer echtes Geld ist NICHT erreicht.**

## Warum neu
Alle 428 zuordenbaren BREAKOUT-Signale seit Maerz, Kauf naechste Eroeffnung, netto 0.15 % je Seite:
- Stop/Ziel wie bisher: Ø -0.77 % je Trade. Zufaellige Aktien am selben Tag: -0.20 %. Rang: Perzentil 4.
- Nur 21 Tage halten: -1.60 % gegen +0.45 % beim Zufall. Perzentil 0.
- Score gegen Ergebnis: Rangkorrelation -0.16. Hoeherer Score = eher schlechter.
- Der Tracker rechnet zu gut: er bucht den Ausloesekurs auch, wenn die Aktie darueber eroeffnet.
  Gleiche Signale: +0.41 % nach Tracker-Regel, -0.79 % mit erreichbaren Kursen und Kosten.

## Was getestet wurde (S&P 500 + 400, Mitgliedschaft je Stichtag, 2013-2026)
| Ansatz | Ergebnis |
|---|---|
| 8 Kurs-/Volumenmerkmale einzeln | kein verlaesslicher Mehrertrag |
| Lernmodell ueber alle Merkmale (walk-forward) | -0.03 % / 20 Tage, nichts |
| 8 von 10 Tagen in der Spitzengruppe (Persistenz) | keine Verbesserung |
| Ruecksetzer im Aufwaertstrend | nichts |
| Momentum Top 20 monatlich | 12.3-18.4 % p.a. je nach Stichtag, SPY ~14 %; Rueckgang -42 bis -53 % |
| Quartalszahlen + Reaktion + 3 Tage (**gewaehlt**) | siehe unten |

## Der gewaehlte Ansatz
2073 Signale, 20 Tage halten: Ø +1.31 % netto, 58 % im Plus. Gegen SPY im selben Fenster ~+0.15 %.
- Depot mit 20 Plaetzen: 6.8 % p.a. bei 40 % investiert; Zufallsdepots Median 4.6 %, Perzentil 96
  (2013-19: 96, 2020-26: 88). Die Latte war 97.5.
- Freies Geld im Index: 15.7 % p.a. gegen SPY 14.5 %, aber Rueckgang -41 % statt -34 %; Alpha t = 0.7.
- 2023, 2024 und 2026 schlechter als SPY (2026: -0.6 % je Trade).
- Die 3 Beobachtungstage verbessern den Einzeltrade nicht messbar; im Depot war der Rueckgang kleiner (-33 statt -42 %).
- Stops schaden: -8 % kostet 0.5 % je Trade, das alte Schema (-4.8/+9) 0.9 %. Daher nur Notbremse -20 %.
- Schwelle: im Test "oberstes Fuenftel", im Code fest 0.20 % vom Kurs (nachtraeglich gewaehlt, fast gleiches Ergebnis).

## Einschraenkungen
Zahlen-Historie nur fuer 829 von 1095 Titeln (Yahoo-Sperre beim Abruf). Aeltere, spaeter verschwundene Aktien
fehlen teilweise. Yahoo koennte alte Schaetzungen nachtraeglich geaendert haben.

## Abbruchregel (vorab festgelegt)
Nach 60 abgeschlossenen Trades (gut ein halbes Jahr): im Schnitt schlechter als SPY -1.0 % -> abschalten.
Ein kleiner echter Vorteil laesst sich mit 60 Trades nicht beweisen, nur ein klarer Fehlschlag erkennen.

## Live seit 26.12.2026 (Papier)
Der Trader kauft die Signale im eToro-Demo-Konto mit 5 % des Kontos je Aktie, hoechstens 20 Aktien (User 26.12.2026).
13-Jahres-Test, freies Geld bar, 0,15 % Kosten je Seite, SPY 14,5 % p.a. / Rueckgang -34 %:
10 x 10 %: 8,2 % p.a., -38 %, 40 % der Signale gekauft | 20 x 5 %: 6,7 %, -34 %, 64 % | 30 x 3,3 %: 6,1 %, -27 %, 82 %.
Allein bleibt das hinter dem SPY, weil im Schnitt nur rund 40 % des Geldes angelegt sind. **Massgeblich fuer die Abbruchregel ist die Bilanz in
`apex_scan2_state.json`** (alle Signale, Kauf Eroeffnung, ohne Kosten), nicht das Trader-Konto.

## Chance auf die Beobachtungsliste (Kalender im Dashboard, `apex_rating.py`, 26.12.2026)

Ziel: Meldung erreicht Ueberraschung >= 0,20 % und Reaktion >= +2 pp. 38.657 Meldungen, Grundquote 11 %. Logistisches Modell aus den
letzten 12 Meldungen der Aktie, 2017-2026 Jahr fuer Jahr nur mit aelteren Daten angepasst.
Nur eigene Listenquote: AUC 0,67. **Fuenf Merkmale der Vorgeschichte: 0,71 (gewaehlt).** Dazu Schwankung, Gewinnrendite, Momentum: 0,72-0,73, kein Mehrwert.
Eingetreten je Band: gering (< 6 %) 3 %, mittel (6-18 %) 11 %, hoch (>= 18 %) 24 %. Von der Liste zum Kaufsignal: 56 %.
**Kein Zusammenhang mit dem Gewinn:** Kaufsignale nach Chance gedrittelt gegen SPY +0,29 / -0,27 / +0,31 % (je +-0,3). Nicht als Auswahlkriterium nutzen.
