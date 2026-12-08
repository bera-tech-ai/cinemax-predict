"use strict";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => Math.round(p * 100) + "%";
const fmtTime = (ms) => new Intl.DateTimeFormat("en-GB", { timeZone: "Africa/Nairobi", hour: "2-digit", minute: "2-digit", hour12: false }).format(new Date(ms)) + " EAT";
const fmtDay = (iso) => new Intl.DateTimeFormat("en-GB", { timeZone: "Africa/Nairobi", weekday: "long", day: "numeric", month: "long" }).format(new Date(iso + "T12:00:00Z"));

function matchRow(m) {
  const p = m.prediction;
  const favLabel = p.favourite.side === "draw"
    ? `Draw is most likely · ${pct(p.favourite.prob)}`
    : `${esc(p.favourite.name)} favourites · ${pct(p.favourite.prob)}`;
  return `<a class="match" href="/match.html?id=${encodeURIComponent(m.id)}&date=${encodeURIComponent(m.date)}">
    <div class="match-top">
      <div class="team"><img src="${esc(m.home.avatar)}" alt="" loading="lazy" onerror="this.style.visibility='hidden'"><span class="name">${esc(m.home.name)}</span></div>
      <span class="vs">VS</span>
      <div class="team away"><span class="name">${esc(m.away.name)}</span><img src="${esc(m.away.avatar)}" alt="" loading="lazy" onerror="this.style.visibility='hidden'"></div>
      <span class="kickoff">${fmtTime(m.startTime)}</span>
    </div>
    <div class="match-bottom">
      <span class="fav">${favLabel}</span>
      <span class="mini">Corners <b>${p.expCorners.toFixed(1)}</b> expected</span>
      <span class="mini">Cards <b>${p.expCards.toFixed(1)}</b> expected</span>
      <div class="bar" role="img" aria-label="Home ${pct(p.homeWin)}, draw ${pct(p.draw)}, away ${pct(p.awayWin)}">
        <i class="h" style="width:${p.homeWin * 100}%"></i><i class="d" style="width:${p.draw * 100}%"></i><i class="a" style="width:${p.awayWin * 100}%"></i>
      </div>
    </div>
    <div class="bar-labels"><span>${esc(m.home.name)} ${pct(p.homeWin)}</span><span>Draw ${pct(p.draw)}</span><span>${esc(m.away.name)} ${pct(p.awayWin)}</span></div>
  </a>`;
}

async function load() {
  const box = $("#fixtures");
  try {
    const r = await fetch("/api/fixtures");
    const j = await r.json();
    if (!r.ok || !j.ok) throw new Error(j.message || "failed");
    let html = "";
    let total = 0;
    for (const day of j.days) {
      const count = day.leagues.reduce((n, g) => n + g.matches.length, 0);
      if (!count) continue;
      total += count;
      html += `<section class="day"><h2>${fmtDay(day.date)}</h2><div class="sub">${count} match${count === 1 ? "" : "es"} · kick-off times in East Africa Time</div>`;
      for (const g of day.leagues) {
        html += `<div class="league">${esc(g.league)}</div>` + g.matches.map(matchRow).join("");
      }
      html += `</section>`;
    }
    box.innerHTML = total
      ? html
      : `<div class="state">No upcoming matches in our six leagues in the next three days.<br>Check back soon — the list refreshes as fixtures are announced.</div>`;
  } catch (e) {
    box.innerHTML = `<div class="state">Predictions could not load right now.<br><a href="/" style="color:#ff6b6f;font-weight:700">Try again</a></div>`;
  }
}
load();
