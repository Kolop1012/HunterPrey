#!/usr/bin/env python3
"""Statistische Auswertung aller Trainings-Sessions in network_persistent/.

Aufruf (nur Python 3 Standardbibliothek, keine Pakete noetig):

    python tools/analyze_sessions.py                     # liest ./network_persistent
    python tools/analyze_sessions.py pfad/zum/ordner     # anderer Ordner
    python tools/analyze_sessions.py --tail 0.25         # Anteil der letzten Epochen fuer das Ergebnis

Schreibt <ordner>/analysis_report.html und eine Kurzfassung auf die Konsole.

Drei Auswertungen:
  1. Zwischen Sessions: welche eingestellten Parameter (session_config.cfg) haengen mit dem Ergebnis zusammen?
     Ergebnis = Mittel ueber die letzten Epochen (Anker-Scores, Fangrate, Durchschnitts-Scores).
     Spearman-Rangkorrelation mit Permutations-p-Wert und Benjamini-Hochberg-Korrektur.
  2. Innerhalb einer Session (PBT): welche Hyperparameter haben die Sippen, die bei der Selektion gewinnen
     (Quelle einer Kopie), im Vergleich zu denen, die ersetzt werden? Mann-Whitney-U-Test auf log-Werten.
  3. Verlauf: Ergebnis-Kurven je Session (kleine SVG-Grafiken), damit man Plateaus und Einbrueche sieht.

Wichtig beim Lesen: Hunter und Preys lernen gegeneinander. Ein hoher Hunter-Score kann auch schwache Preys
bedeuten. Die Anker-Scores (gegen eingefrorene Gegner) sind deshalb das bessere Mass. Mit wenigen Sessions
ist jede Korrelation nur ein Hinweis; der Bericht markiert, wie belastbar ein Befund ist.
"""

import argparse
import csv
import html
import math
import os
import random
import statistics
import sys

# Ergebnis-Spalten aus training_log.csv (die vorhandenen werden benutzt), mit Richtung "hoeher = besser fuer ...".
OUTCOMES = [
    ("anchor_hunter_score", "Anker-Test Hunter", "hoeher = Hunter besser gegen feste Gegner"),
    ("anchor_prey_score", "Anker-Test Preys", "hoeher = Preys besser gegen feste Gegner"),
    ("catch_fraction", "Fangrate", "Balance: hoeher = Hunter ueberlegen"),
    ("hunter_avg", "Hunter-Score (Mittel)", "hoeher = Hunter besser (relativ zu den Preys)"),
    ("prey_avg", "Prey-Score (Mittel)", "hoeher = Preys besser (relativ zu den Huntern)"),
]
PBT_SKIP = {"epoch", "group", "tribe"}
# Werte nahe 1: Vergleich auf log(1 - x) (wie die PBT sie mutiert)
ONE_MINUS = {"adam_beta1", "adam_beta2", "rl_gamma", "gae_lambda"}
# Laufzeit-/Verwaltungs-Einstellungen, die nichts ueber das Lernen sagen
META_PARAMS = {"epochs", "save_every_epochs", "render_every", "automationen"}
MIN_SESSIONS = 4


# ---------------------------------------------------------------- Einlesen

def read_cfg(path):
    values = {}
    autos = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                if key == "auto":
                    autos.append(val)
                    continue
                try:
                    values[key] = float(val)
                except ValueError:
                    values[key] = val
    except OSError:
        pass
    if autos:
        values["automationen"] = "; ".join(sorted(autos))
    return values


def read_csv(path):
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            raw = list(csv.reader(f))
    except OSError:
        return []
    if not raw:
        return []
    header = raw[0]
    rows = []
    for r in raw[1:]:
        # Aeltere training_log.csv hatten vor mean_hidden ein doppeltes Komma (eine leere Spalte zu viel).
        if len(r) == len(header) + 1 and "mean_hidden" in header:
            k = header.index("mean_hidden")
            if r[k] == "":
                del r[k]
        rows.append(dict(zip(header, r)))
    out = []
    for r in rows:
        conv = {}
        for k, v in r.items():
            try:
                conv[k] = float(v)
            except (TypeError, ValueError):
                conv[k] = v
        out.append(conv)
    return out


def load_sessions(root, tail):
    sessions = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "training_log.csv")):
            continue
        log = read_csv(os.path.join(d, "training_log.csv"))
        if not log:
            continue
        cfg = read_cfg(os.path.join(d, "session_config.cfg"))
        info = read_cfg(os.path.join(d, "session_info.txt"))
        n_tail = max(1, int(round(len(log) * tail)))
        last = log[-n_tail:]
        outcome = {}
        for key, _, _ in OUTCOMES:
            vals = [r[key] for r in last if isinstance(r.get(key), float) and not math.isnan(r[key])]
            # Anker-Tests laufen nur alle paar Epochen; 0 = noch kein Test.
            if key.startswith("anchor_"):
                vals = [v for v in vals if v != 0.0]
            if vals:
                outcome[key] = statistics.fmean(vals)
        secs = [r["seconds"] for r in log if isinstance(r.get("seconds"), float)]
        sessions.append({
            "name": name,
            "dir": d,
            "cfg": cfg,
            "info": info,
            "log": log,
            "epochs": len(log),
            "outcome": outcome,
            "sec_per_epoch": statistics.fmean(secs) if secs else float("nan"),
            "loaded": bool(info.get("loaded_checkpoint")),
            "evolution": read_csv(os.path.join(d, "evolution_log.csv")),
            "pbt": read_csv(os.path.join(d, "pbt_log.csv")),
        })
    return sessions


# ---------------------------------------------------------------- Statistik

def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    if sa == 0 or sb == 0:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def spearman(x, y, perms=2000, rng=None):
    rx, ry = ranks(x), ranks(y)
    rho = pearson(rx, ry)
    rng = rng or random.Random(1)
    count = 0
    ry2 = list(ry)
    for _ in range(perms):
        rng.shuffle(ry2)
        if abs(pearson(rx, ry2)) >= abs(rho) - 1e-12:
            count += 1
    return rho, (count + 1) / (perms + 1)


def mann_whitney(a, b):
    """Zweiseitiger U-Test (Normalnaeherung mit Bindungskorrektur). Rueckgabe: Effekt (P(a>b) - 0.5)*2, p."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 0.0, 1.0
    allv = a + b
    r = ranks(allv)
    r1 = sum(r[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    n = n1 + n2
    ties = {}
    for v in allv:
        ties[v] = ties.get(v, 0) + 1
    tie_term = sum(t ** 3 - t for t in ties.values()) / (n * (n - 1)) if n > 1 else 0.0
    sigma = math.sqrt(n1 * n2 / 12.0 * ((n + 1) - tie_term))
    if sigma == 0:
        return 0.0, 1.0
    z = (u1 - mu) / sigma
    p = math.erfc(abs(z) / math.sqrt(2.0))
    effect = (u1 / (n1 * n2) - 0.5) * 2.0   # rank-biserial: +1 = Gewinner immer hoeher
    return effect, p


def bh_adjust(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    q = [0.0] * m
    prev = 1.0
    for rank_i in range(m - 1, -1, -1):
        i = order[rank_i]
        val = min(prev, ps[i] * m / (rank_i + 1))
        q[i] = val
        prev = val
    return q


def strength(q, n):
    if n < MIN_SESSIONS:
        return "zu wenig Daten"
    if q < 0.05:
        return "belastbar"
    if q < 0.2:
        return "Hinweis"
    return "unklar"


# ---------------------------------------------------------------- Auswertung 1: zwischen Sessions

def varying_params(sessions):
    keys = set()
    for s in sessions:
        keys.update(s["cfg"].keys())
    out = []
    for k in sorted(keys):
        if k in META_PARAMS:
            continue
        vals = [s["cfg"].get(k) for s in sessions]
        present = [v for v in vals if v is not None]
        if len(set(map(str, present))) > 1:
            out.append(k)
    return out


def between_sessions(sessions, rng):
    results = []
    params = varying_params(sessions)
    for key, label, _ in OUTCOMES:
        rows = [s for s in sessions if key in s["outcome"]]
        for p in params:
            pairs = [(s["cfg"][p], s["outcome"][key]) for s in rows if isinstance(s["cfg"].get(p), float)]
            if len(pairs) < 3 or len(set(x for x, _ in pairs)) < 2:
                continue
            x = [a for a, _ in pairs]
            y = [b for _, b in pairs]
            rho, pval = spearman(x, y, rng=rng)
            groups = {}
            for a, b in pairs:
                groups.setdefault(a, []).append(b)
            results.append({"outcome": key, "outcome_label": label, "param": p, "n": len(pairs),
                            "rho": rho, "p": pval, "groups": groups})
    if results:
        q = bh_adjust([r["p"] for r in results])
        for r, qq in zip(results, q):
            r["q"] = qq
            r["strength"] = strength(qq, r["n"])
    results.sort(key=lambda r: (r["q"], -abs(r["rho"])))
    return results, params


# ---------------------------------------------------------------- Auswertung 2: PBT innerhalb der Sessions

def pbt_selection(sessions):
    """Vergleicht die Hyperparameter von Gewinner-Sippen (Quelle) mit ersetzten Sippen (Ziel)."""
    winners, losers = {}, {}
    events_used = 0
    for s in sessions:
        pbt, evo = s["pbt"], s["evolution"]
        if not pbt or not evo:
            continue
        hp_keys = [k for k in pbt[0].keys() if k not in PBT_SKIP]
        # letzter bekannter Stand je (Gruppe, Sippe) vor einer Epoche
        history = {}
        for r in pbt:
            if not isinstance(r.get("tribe"), float):
                continue
            history.setdefault((r["group"], int(r["tribe"])), []).append(r)

        def state_before(group, tribe, epoch):
            best = None
            for r in history.get((group, tribe), []):
                if r["epoch"] < epoch:
                    best = r
                else:
                    break
            return best

        for e in evo:
            if e.get("type") not in ("copy", "mutated_copy", "crossover") or not isinstance(e.get("epoch"), float):
                continue
            group = e.get("group")
            if not isinstance(e.get("target"), float) or not isinstance(e.get("source"), float):
                continue
            # target/source sind wie tribe in pbt_log kompakte Sippen-Slots.
            src = state_before(group, int(e["source"]), e["epoch"])
            dst = state_before(group, int(e["target"]), e["epoch"])
            if src is None or dst is None:
                continue
            events_used += 1
            for k in hp_keys:
                a, b = src.get(k), dst.get(k)
                if not (isinstance(a, float) and isinstance(b, float)):
                    continue
                if k in ONE_MINUS:
                    if a >= 1 or b >= 1:
                        continue
                    a, b = 1.0 - a, 1.0 - b
                if a > 0 and b > 0:
                    winners.setdefault((group, k), []).append(math.log(a))
                    losers.setdefault((group, k), []).append(math.log(b))
    results = []
    for (group, k), w in winners.items():
        l = losers[(group, k)]
        eff, p = mann_whitney(w, l)
        wm, lm = math.exp(statistics.median(w)), math.exp(statistics.median(l))
        if k in ONE_MINUS:
            wm, lm, eff = 1.0 - wm, 1.0 - lm, -eff   # Effekt wieder auf den Wert selbst bezogen
        results.append({"group": group, "param": k, "n": len(w), "effect": eff, "p": p,
                        "win_median": wm, "lose_median": lm})
    if results:
        q = bh_adjust([r["p"] for r in results])
        for r, qq in zip(results, q):
            r["q"] = qq
            r["strength"] = "zu wenig Daten" if r["n"] < 8 else ("belastbar" if qq < 0.05 else ("Hinweis" if qq < 0.2 else "unklar"))
    results.sort(key=lambda r: (r["q"], -abs(r["effect"])))
    return results, events_used


# ---------------------------------------------------------------- Bericht

CSS = """
body{font:14px/1.45 system-ui,Segoe UI,sans-serif;margin:24px auto;max-width:1100px;color:#222;padding:0 16px}
h1{font-size:22px}h2{font-size:18px;margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:4px}
table{border-collapse:collapse;width:100%;margin:8px 0 16px}th,td{padding:4px 8px;border-bottom:1px solid #eee;text-align:left;vertical-align:top}
th{background:#f6f6f6;font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums}
.tag{display:inline-block;padding:1px 6px;border-radius:8px;font-size:12px}
.belastbar{background:#d8f0dc;color:#1d5e2a}.Hinweis{background:#fff1c9;color:#7a5a00}.unklar{background:#eee;color:#555}
.zu{background:#f3e0e0;color:#7a2b2b}
.note{color:#555;font-size:13px}.grid{display:flex;flex-wrap:wrap;gap:12px}
.card{border:1px solid #e3e3e3;border-radius:8px;padding:8px;width:340px}.card b{font-size:12px}
"""


def tag(s):
    cls = "zu" if s.startswith("zu") else s
    return '<span class="tag %s">%s</span>' % (cls, html.escape(s))


def fmt(v, digits=4):
    if isinstance(v, float):
        if v != v:
            return "–"
        return ("%." + str(digits) + "g") % v
    return html.escape(str(v))


def sparkline(values, width=320, height=60, color="#2b6cb0"):
    vals = [v for v in values if isinstance(v, float) and v == v]
    if len(vals) < 2:
        return '<svg width="%d" height="%d"></svg>' % (width, height)
    lo, hi = min(vals), max(vals)
    if hi == lo:
        hi = lo + 1.0
    pts = []
    for i, v in enumerate(values):
        if not (isinstance(v, float) and v == v):
            continue
        x = i / (len(values) - 1) * (width - 4) + 2
        y = height - 2 - (v - lo) / (hi - lo) * (height - 4)
        pts.append("%.1f,%.1f" % (x, y))
    return ('<svg width="%d" height="%d" style="background:#fafafa"><polyline fill="none" stroke="%s" stroke-width="1.5" points="%s"/>'
            '<text x="2" y="10" font-size="9" fill="#888">%s</text><text x="2" y="%d" font-size="9" fill="#888">%s</text></svg>'
            % (width, height, color, " ".join(pts), fmt(hi, 3), height - 2, fmt(lo, 3)))


def smooth(values, k):
    out = []
    for i in range(len(values)):
        win = [v for v in values[max(0, i - k + 1):i + 1] if isinstance(v, float) and v == v]
        out.append(statistics.fmean(win) if win else float("nan"))
    return out


def write_report(path, root, sessions, between, params, pbt, pbt_events, tail):
    h = ["<!DOCTYPE html><html lang='de'><head><meta charset='utf-8'><title>HunterPrey Session-Analyse</title><style>",
         CSS, "</style></head><body>"]
    h.append("<h1>HunterPrey – Session-Analyse</h1>")
    h.append("<p class='note'>Ordner: %s · %d Sessions · Ergebnis = Mittel der letzten %d%% der Epochen jeder Session.</p>"
             % (html.escape(os.path.abspath(root)), len(sessions), int(tail * 100)))

    # Uebersicht
    h.append("<h2>Sessions</h2><table><tr><th>Session</th><th class='num'>Epochen</th><th class='num'>s/Epoche</th>")
    present = [k for k, _, _ in OUTCOMES if any(k in s["outcome"] for s in sessions)]
    for k in present:
        h.append("<th class='num'>%s</th>" % html.escape(dict((a, b) for a, b, _ in OUTCOMES)[k]))
    h.append("</tr>")
    for s in sessions:
        h.append("<tr><td>%s%s</td><td class='num'>%d</td><td class='num'>%s</td>" % (
            html.escape(s["name"]), " <span class='note'>(Checkpoint geladen)</span>" if s["loaded"] else "",
            s["epochs"], fmt(s["sec_per_epoch"], 3)))
        for k in present:
            h.append("<td class='num'>%s</td>" % fmt(s["outcome"].get(k, float("nan")), 3))
        h.append("</tr>")
    h.append("</table>")

    # 1: zwischen Sessions
    h.append("<h2>1. Welche Einstellungen haengen mit dem Ergebnis zusammen?</h2>")
    h.append("<p class='note'>Spearman-Rangkorrelation zwischen eingestelltem Wert und Ergebnis ueber alle Sessions, "
             "p-Wert per Permutation, q = nach Benjamini-Hochberg fuer die vielen gleichzeitigen Tests korrigiert. "
             "Rho &gt; 0: groesserer Wert, hoeheres Ergebnis. Unterschiedliche Parameter wurden oft gemeinsam geaendert – "
             "dann ist nicht zu trennen, welcher wirkt. Fuer belastbare Aussagen pro Einstellung mehrere Seeds laufen lassen.</p>")
    if len(sessions) < MIN_SESSIONS:
        h.append("<p>Nur %d Session(s) – fuer einen Vergleich zwischen Sessions braucht es mindestens %d.</p>" % (len(sessions), MIN_SESSIONS))
    if params:
        h.append("<p class='note'>Unterschiedlich eingestellt: %s</p>" % html.escape(", ".join(params)))
    if between:
        h.append("<table><tr><th>Ergebnis</th><th>Parameter</th><th class='num'>n</th><th class='num'>rho</th><th class='num'>p</th><th class='num'>q</th><th>Befund</th><th>Mittel je Wert</th></tr>")
        for r in between[:60]:
            groups = sorted(r["groups"].items())
            gtxt = ", ".join("%s → %s (%d)" % (fmt(k, 3), fmt(statistics.fmean(v), 3), len(v)) for k, v in groups[:8])
            if len(groups) > 8:
                gtxt += ", …"
            h.append("<tr><td>%s</td><td>%s</td><td class='num'>%d</td><td class='num'>%+.2f</td><td class='num'>%s</td><td class='num'>%s</td><td>%s</td><td class='note'>%s</td></tr>"
                     % (html.escape(r["outcome_label"]), html.escape(r["param"]), r["n"], r["rho"], fmt(r["p"], 2), fmt(r["q"], 2), tag(r["strength"]), html.escape(gtxt)))
        h.append("</table>")
    else:
        h.append("<p>Keine auswertbaren Unterschiede zwischen den Sessions.</p>")

    # 2: PBT
    h.append("<h2>2. Welche Hyperparameter setzen sich in der PBT-Selektion durch?</h2>")
    h.append("<p class='note'>Bei jeder Selektion wird eine schwache Sippe durch die Kopie einer starken ersetzt. Verglichen werden die "
             "Werte der Gewinner (Quelle) mit denen der Verlierer (Ziel) zum Zeitpunkt der Selektion, Mann-Whitney-U auf log-Werten. "
             "Effekt +1: Gewinner hatten immer den groesseren Wert, −1: immer den kleineren. Benutzte Selektionen: %d.</p>" % pbt_events)
    if pbt:
        h.append("<table><tr><th>Rolle</th><th>Hyperparameter</th><th class='num'>n</th><th class='num'>Median Gewinner</th><th class='num'>Median Verlierer</th><th class='num'>Effekt</th><th class='num'>q</th><th>Befund</th></tr>")
        for r in pbt[:40]:
            h.append("<tr><td>%s</td><td>%s</td><td class='num'>%d</td><td class='num'>%s</td><td class='num'>%s</td><td class='num'>%+.2f</td><td class='num'>%s</td><td>%s</td></tr>"
                     % (html.escape(str(r["group"])), html.escape(r["param"]), r["n"], fmt(r["win_median"], 3), fmt(r["lose_median"], 3), r["effect"], fmt(r["q"], 2), tag(r["strength"])))
        h.append("</table>")
    else:
        h.append("<p>Keine PBT-Selektionen mit Hyperparameter-Daten gefunden (pbt_log.csv / evolution_log.csv leer, z. B. mit "
                 "„Ein Netz je Rolle“ oder sehr kurzen Laeufen).</p>")

    # 3: Verlauf
    h.append("<h2>3. Verlauf je Session</h2><p class='note'>Gleitendes Mittel ueber 10 Epochen. Blau: Anker-Test Hunter (sonst Hunter-Mittel), Rot: Anker-Test Preys (sonst Prey-Mittel), Grau: Fangrate.</p><div class='grid'>")
    for s in sessions:
        log = s["log"]

        def col(k):
            vals = [r.get(k) if isinstance(r.get(k), float) else float("nan") for r in log]
            if k.startswith("anchor_"):
                vals = [v if v != 0.0 else float("nan") for v in vals]
            return vals
        hk = "anchor_hunter_score" if any(v == v for v in col("anchor_hunter_score")) else "hunter_avg"
        pk = "anchor_prey_score" if any(v == v for v in col("anchor_prey_score")) else "prey_avg"
        h.append("<div class='card'><b>%s</b><br>%s%s%s</div>" % (
            html.escape(s["name"]),
            sparkline(smooth(col(hk), 10), color="#2b6cb0"),
            sparkline(smooth(col(pk), 10), color="#c53030"),
            sparkline(smooth(col("catch_fraction"), 10), color="#777")))
    h.append("</div></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(h))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default="network_persistent")
    ap.add_argument("--tail", type=float, default=0.25, help="Anteil der letzten Epochen fuer das Ergebnis (Standard 0.25)")
    ap.add_argument("--min-epochs", type=int, default=5, help="kuerzere Sessions ignorieren (Standard 5)")
    args = ap.parse_args()
    if not os.path.isdir(args.folder):
        print("Ordner nicht gefunden: %s" % args.folder)
        return 1
    sessions = [s for s in load_sessions(args.folder, args.tail) if s["epochs"] >= args.min_epochs]
    if not sessions:
        print("Keine Sessions mit mindestens %d Epochen gefunden." % args.min_epochs)
        return 1
    rng = random.Random(12345)
    between, params = between_sessions(sessions, rng)
    pbt, pbt_events = pbt_selection(sessions)
    out = os.path.join(args.folder, "analysis_report.html")
    write_report(out, args.folder, sessions, between, params, pbt, pbt_events, args.tail)

    print("%d Sessions ausgewertet, Bericht: %s" % (len(sessions), out))
    top = [r for r in between if r["strength"] in ("belastbar", "Hinweis")][:8]
    if top:
        print("\nEinstellungen mit Zusammenhang zum Ergebnis:")
        for r in top:
            print("  %-22s %-24s rho %+.2f  q %.3f  (%s, n=%d)" % (r["outcome_label"], r["param"], r["rho"], r["q"], r["strength"], r["n"]))
    elif len(sessions) < MIN_SESSIONS:
        print("Zu wenige Sessions fuer einen Vergleich (mindestens %d)." % MIN_SESSIONS)
    else:
        print("Kein belastbarer Zusammenhang zwischen Einstellungen und Ergebnis gefunden.")
    toph = [r for r in pbt if r["strength"] in ("belastbar", "Hinweis")][:8]
    if toph:
        print("\nPBT: Gewinner-Sippen unterscheiden sich bei:")
        for r in toph:
            print("  %-6s %-18s Gewinner %.4g vs. Verlierer %.4g  Effekt %+.2f  q %.3f" % (r["group"], r["param"], r["win_median"], r["lose_median"], r["effect"], r["q"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
