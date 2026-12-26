#!/bin/bash
# ApexScan 2 auf der Oracle-VM. Cron: 17 3,5 * * 2-6 (UTC). Zweiter Lauf ist Reserve und folgenlos.
# Eigener Klon, damit ein Git-Problem hier niemals den Trader (~/ApexTradeHub) anhaelt.
# Telegram verschickt GitHub: der Push von apex_scan2_message.json startet apex_scan2_notify.yml.
REPO=~/apex_scan2_repo; LOG=~/scan2.log; FILES="apex_scan2_state.json apex_scan2_message.json apex_earnings_calendar.json apex_earn_history.json"
exec 9>~/.scan2.lock; flock -n 9 || exit 0
{
  echo "=== $(date -u +'%F %T') UTC"
  cd "$REPO" || exit 1
  git fetch -q --depth 1 origin master && git reset -q --hard origin/master || { echo "FEHLER: Git"; exit 1; }
  timeout 900 python3 apex_scan2.py || { echo "FEHLER: Scan"; exit 1; }
  timeout 300 python3 apex_calendar.py || echo "Kalender nicht aktualisiert"
  [ -z "$(git status --porcelain -- $FILES)" ] && { echo "nichts Neues"; exit 0; }
  T=$(mktemp -d); for f in $FILES; do [ -f "$f" ] && cp "$f" "$T/"; done
  for i in 1 2 3 4 5; do
    git add $(ls $FILES 2>/dev/null) && git commit -q -m "Scan2 $(date -u +'%F %H:%M') (Oracle)"
    git push -q origin HEAD:master && { echo "gepusht"; break; }
    sleep $((i * 5)); git fetch -q --depth 1 origin master && git reset -q --hard origin/master; cp "$T"/* .
  done
  rm -rf "$T"
} >> "$LOG" 2>&1
