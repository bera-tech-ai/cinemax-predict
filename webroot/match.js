"use strict";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => (p == null ? "—" : Math.round(p * 100) + "%");
const fmtKick = (ms) => new Intl.DateTimeFormat("en-GB", {
  timeZone: "Africa/Nairobi", weekday: "long", day: "numeric", month: "long",
  hour: "2-digit", minute: "2-digit", hour12: false,
}).format(new Date(ms)) + " EAT";
const fmtDate = (ms) => new Intl.DateTimeFormat("en-GB", {
  timeZone: "Africa/Nairobi", day: "numeric", month: "short", year: "numeric",
}).format(new Date(ms));

function prow(label, prob, red) {
  return `<div class="prow"><span>${esc(label)}</span><span class="v${red ? " red" : ""}">${pct(prob)}</span></div>
          <div class="pbar${red ? "" : " grey"}"><i style="width:${Math.round((prob || 0) * 100)}%"></i></div>`;
}
function formPanel(name, list) {
  if (!list.length) return `<div class="panel"><h3>${esc(name)} — last 5</h3><p class="none">No recent results in our data.</p></div>`;
  const pills = list.map((m) => `<span class="pill ${m.result}">${m.result}</span>`).join("");
  const rows = list.map((m) =>
    `<li><span>${esc(m.homeName)} v ${esc(m.awayName)}</span><b>${m.homeScore}–${m.awayScore}</b></li>`).join("");
  return `<div class="panel"><h3>${esc(name)} — last 5</h3><div class="form-pills">${pills}</div><ul class="form-list">${rows}</ul></div>`;
}
function suspPanel(name, s) {
  const body = s.players.length
    ? s.players.map((p) => `<div class="susp">⛔ ${esc(p.player)} <span class="none">(sent off ${esc(p.minute)}′)</span></div>`).join("") +
      (s.lastMatch ? `<p class="note" style="margin-top:10px">From ${esc(s.lastMatch.homeTeam)} v ${esc(s.lastMatch.awayTeam)}, ${esc(s.lastMatch.date)}.</p>` : "")
    : `<p class="none">No red-card suspension from the last match we hold.</p>`;
  return `<div class="panel"><h3>${esc(name)} — unavailable</h3><p class="note">Red-card suspensions only. Injuries are not covered yet.</p>${body}</div>`;
}
function posLine(st) {
  return st ? `${st.rank}${st.rank === 1 ? "st" : st.rank === 2 ? "nd" : st.rank === 3 ? "rd" : "th"} · ${st.points} pts` : "Table position unavailable";
}

async function load() {
  const box = $("#card");
  const q = new URLSearchParams(location.search);
  try {
    const r = await fetch(`api/match?id=${encodeURIComponent(q.get("id") || "")}&date=${encodeURIComponent(q.get("date") || "")}`);
    const j = await r.json();
    if (!r.ok || !j.ok) throw new Error(j.message || "failed");
    const f = j.fixture, p = j.prediction;
    document.title = `${f.home.name} v ${f.away.name} — Cinemax Predict`;
    const thin = (!p.homeRatingFound || !p.awayRatingFound)
      ? `<p class="note" style="margin-top:10px">Limited data for one of these teams in this competition — that side uses league-average ratings, so treat this card with extra care.</p>` : "";
    const meetings = j.meetings.length
      ? `<ul class="form-list">${j.meetings.map((m) =>
          `<li><span>${fmtDate(m.startTime)} · ${esc(m.homeName)} v ${esc(m.awayName)}</span><b>${m.homeScore}–${m.awayScore}</b></li>`).join("")}</ul>`
      : `<p class="none">No recent meetings between these teams in the data we hold.</p>`;
    const firstGoal = p.firstGoal && p.firstGoal.penalty != null
      ? prow("First goal is a penalty", p.firstGoal.penalty)
        + prow("First goal from open play or a header", p.firstGoal.openPlayOrHeader)
        + `<p class="note">League average. Our data records penalty goals but not headers separately, so headers are not split out or guessed.</p>`
      : `<p class="none">Not available for this league.</p>`;

    box.innerHTML = `
    <section class="card-head">
      <div class="league-line">${esc(f.league)}${f.round ? " · " + esc(f.round) : ""}</div>
      <div class="teams-big">
        <div class="t"><img src="${esc(f.home.avatar)}" alt="" onerror="this.style.visibility='hidden'">
          <div class="name">${esc(f.home.name)}</div><div class="pos">${posLine(j.standings.home)}</div></div>
        <span class="vs">VS</span>
        <div class="t"><img src="${esc(f.away.avatar)}" alt="" onerror="this.style.visibility='hidden'">
          <div class="name">${esc(f.away.name)}</div><div class="pos">${posLine(j.standings.away)}</div></div>
      </div>
      <div class="kickoff-big">${fmtKick(f.startTime)}</div>
      <p class="explain">${esc(j.explanation)}</p>
      ${thin}
    </section>

    <div class="grid">
      <div class="panel">
        <h3>Result</h3><p class="note">The model's strongest market in backtesting.</p>
        ${prow(f.home.name + " win", p.homeWin, p.favourite.side === "home")}
        ${prow("Draw", p.draw, p.favourite.side === "draw")}
        ${prow(f.away.name + " win", p.awayWin, p.favourite.side === "away")}
        <p class="note">Expected goals ${p.xGHome.toFixed(2)} – ${p.xGAway.toFixed(2)}.</p>
      </div>
      <div class="panel">
        <h3>Corners</h3><p class="note">Beat guessing in backtesting.</p>
        <div class="big-num">${p.expCorners.toFixed(1)} <small>expected</small></div>
        ${prow("Over 9.5 corners", p.over95Corners, true)}
        ${prow("Under 9.5 corners", p.under95Corners)}
      </div>
      <div class="panel">
        <h3>Cards</h3><p class="note">Yellow + red. Beat guessing in backtesting.</p>
        <div class="big-num">${p.expCards.toFixed(1)} <small>expected</small></div>
        ${prow("Over 3.5 cards", p.over35Cards, true)}
        ${prow("Under 3.5 cards", p.under35Cards)}
      </div>
      <div class="panel">
        <h3>Goals</h3><p class="note">Shown for context — no proven edge here.</p>
        ${prow("Over 2.5 goals", p.over25)}
        ${prow("Under 2.5 goals", p.under25)}
        ${prow("Both teams score — yes", p.bttsYes)}
        ${prow("Both teams score — no", p.bttsNo)}
      </div>
      <div class="panel">
        <h3>Specials</h3><p class="note">Rare events, shown as chances only, from each team's recent penalty and red-card rates. 0% means none recorded for these teams in the sample — not impossible.</p>
        ${prow("Penalty awarded in the match", p.penaltyAwarded)}
        ${prow("Red card in the match", p.redCard)}
      </div>
      <div class="panel">
        <h3>How the first goal is scored</h3>
        ${firstGoal}
      </div>
      ${formPanel(f.home.name, j.form.home)}
      ${formPanel(f.away.name, j.form.away)}
      <div class="panel">
        <h3>Last meetings</h3><p class="note">Most recent first, from the results we hold.</p>
        ${meetings}
      </div>
      ${suspPanel(f.home.name, j.suspensions.home)}
      ${suspPanel(f.away.name, j.suspensions.away)}
    </div>`;
  } catch (e) {
    box.innerHTML = `<div class="state">This prediction card could not load.<br><a href="./" style="color:#ff6b6f;font-weight:700">Back to all matches</a></div>`;
  }
}
load();
