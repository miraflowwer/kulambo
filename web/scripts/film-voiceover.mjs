/**
 * Films the narrated demo from the running site and cuts it to the recorded voice.
 * Needs ffmpeg, `pnpm dev` in another terminal, and Chromium (`pnpm exec playwright-core install chromium`).
 * Usage: node scripts/film-voiceover.mjs <site URL> <work dir> [--sheet] [--only=rise,brief]
 * Shot times are seconds into web/voiceover/voiceover.flac.
 * --sheet writes one still a second instead of video. --only films just those shots again.
 * Writes <work dir>/picture.mp4 and cues.json, the subtitle file, and the chapters and text shown on the home page.
 * scripts/mix-demo.py then adds the sound.
 */
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const [SITE = "http://localhost:5173/", WORK = "film-work"] = process.argv.slice(2);
const SHEET = process.argv.includes("--sheet");
const ONLY = process.argv.find((arg) => arg.startsWith("--only="))?.slice(7).split(",");
const VOICE_DIR = fileURLToPath(new URL("../voiceover/", import.meta.url));
const DEMO_DATA = fileURLToPath(new URL("../src/data/demo.json", import.meta.url));
const FPS = 30;
const FRAME = { width: 1920, height: 1080 };
const LEAD_IN = 0.5;
const WORKERS = 4;
const FONTS = "/node_modules/@fontsource-variable/hanken-grotesk/files/hanken-grotesk-latin-wght-normal.woff2";
const PAGE_WIDTH = 1200;
const WINDOW_HEIGHT = 740;
const ADDRESS = "kulambo.pages.dev";
/** The camera centres above the middle so subtitles never cover what is being shown. */
const CENTER_Y = 470;
const BLEND = 0.4;
/** After a click the site needs this long to finish its own transitions. */
const SETTLE = 1.2;

const QUANTILES = ["5%", "10%", "50%", "90%", "95%"];
const cell = (week, row) =>
  `<i style="grid-area:${row + 1}/${week + 2};opacity:clamp(0.1, calc(var(--grid, 0) * 11 - ${week} - ${row * 0.4}), 1);background:${row === 2 ? "#0b7a5c" : row === 1 || row === 3 ? "#7dbfae" : "#bfe0d7"}"></i>`;
const bar = (name, note, score, order, color, dim) =>
  `<p style="grid-row:${order + 1};opacity:${dim}">${name}<small>${note}</small></p>
  <div style="grid-row:${order + 1};opacity:${dim}"><i style="width:calc(${(score / 63.72) * 82}% * clamp(0, calc(var(--bars, 0) * 1.6 - ${order * 0.2}), 1));background:${color}"></i><b style="opacity:clamp(0, calc(var(--bars, 0) * 5 - ${2.6 + order * 0.5}), 1)">${score.toFixed(2)}</b></div>`;
const reveal = (name, html, tag = "div") => `<${tag} class="in" style="--v:var(--${name}, 0)">${html}</${tag}>`;
const DIM = "calc(1 - var(--winner, 0) * 0.65)";

/** Full-frame scenes. Model figures come from the shipped LightGBM bundle and paper/tables/table1_holdout_leaderboard.md. */
const SCENES = `<style>
#model .body { display: grid; grid-template-columns: 1fr 480px; gap: 36px; }
#model .grid { display: grid; grid-template: repeat(5, 1fr) 40px / 100px repeat(8, 1fr); gap: 12px; }
#model .grid i { border-radius: 12px; }
#model .grid span { align-self: center; font-size: 28px; font-weight: 600; color: #50525a; }
#model .grid .week { grid-row: 6; text-align: center; }
#model .side { display: grid; align-content: space-between; font-size: 34px; color: #50525a; }
#model .side b { display: block; font-size: 104px; line-height: 1; letter-spacing: -0.04em; color: #0b0b0d; }
#model .side ul { padding: 0; }
#model .side li { list-style: none; margin-top: 14px; padding: 12px 24px; border-radius: 18px; background: #e9f0fc; color: #164ba8; font-weight: 700; }
#split .body { display: grid; align-content: center; gap: 44px; }
#split .years { display: grid; grid-template-columns: 11fr 3fr 2.4fr; gap: 12px; }
#split .years div { height: 220px; border-radius: 26px; padding: 40px 32px; color: #fff; font-size: 38px; font-weight: 700; line-height: 1.25; white-space: nowrap; }
#split .years small { display: block; font-size: 30px; font-weight: 500; }
#split .note { font-size: 42px; color: #50525a; }
#split .note b { color: #0b0b0d; }
#result .body { display: grid; grid-template-columns: 470px 1fr; grid-template-rows: repeat(4, 1fr); align-items: center; gap: 10px 30px; }
#result .body p { grid-column: 1; font-size: 40px; font-weight: 700; line-height: 1.15; }
#result .body small { display: block; font-size: 28px; font-weight: 500; color: #50525a; }
#result .body div { grid-column: 2; display: flex; align-items: center; gap: 22px; height: 84px; }
#result .body i { height: 100%; border-radius: 14px; }
#result .body b { font-size: 44px; font-weight: 800; }
#judgment, #close { align-content: center; grid-template-rows: none; gap: 36px; font-size: 124px; font-weight: 800; line-height: 1.04; letter-spacing: -0.035em; }
#judgment .soft { color: #1d5fd1; }
#close { padding-bottom: 230px; gap: 26px; }
#close .name { font-size: 210px; letter-spacing: -0.045em; line-height: 1; }
#close .lines { display: flex; gap: 44px; font-size: 62px; letter-spacing: -0.02em; }
#close .site { justify-self: start; margin-top: 34px; padding: 22px 46px 26px; border-radius: 99px; background: #fff; color: #1d5fd1; font-size: 68px; letter-spacing: -0.02em; }
#chart { padding: 0; }
#chart svg { position: absolute; inset: 0; width: 100%; height: 100%; }
#chart .tag { position: absolute; left: 150px; top: 84px; }
#chart .tag small { display: block; font-size: 38px; font-weight: 600; color: #50525a; }
#chart .tag b { display: block; font-size: 220px; font-weight: 800; line-height: 1; letter-spacing: -0.05em; font-variant-numeric: tabular-nums; }
#chart .pair { display: flex; gap: 90px; }
#chart .words { display: flex; gap: 70px; font-size: 116px; font-weight: 800; letter-spacing: -0.035em; }
#chart .ask { font-size: 116px; font-weight: 800; letter-spacing: -0.035em; }
</style>
<div class="card" id="model"><div><h2>LightGBM: 40 small models</h2><p>One for each of 8 weeks ahead and 5 points in the range</p></div>
<div class="body"><div class="panel grid">${QUANTILES.map((q, i) => `<span style="grid-area:${i + 1}/1">${q}</span>`).join("")}${Array.from({ length: 8 }, (_, w) => QUANTILES.map((_, q) => cell(w, q)).join("") + `<span class="week" style="grid-column:${w + 2}">${w === 0 ? "Week 1" : w + 1}</span>`).join("")}</div>
<div class="panel side">${reveal("trees", "<b>4,000</b>decision trees")}<ul>${reveal("cases", "Past cases", "li")}${reveal("weather", "Weather", "li")}${reveal("season", "Time of year", "li")}</ul></div></div></div>
<div class="card" id="split"><div><h2>${reveal("rules", "Rules first. Then one test.", "span")}</h2></div>
<div class="panel body"><div class="years"><div class="in" style="--v:var(--train);background:#0b7a5c">2010 to 2020<small>Train</small></div><div class="in" style="--v:var(--tune);background:#50525a">2021 to 2023<small>Choose settings</small></div><div class="in" style="--v:var(--held);background:#1d5fd1">2024, 2025<small>Test</small></div></div>
${reveal("refit", "Each forecast saw <b>only earlier weeks</b>. Retrained every 13 weeks.", 'p').replace('class="in"', 'class="in note"')}</div></div>
<div class="card" id="result"><div><h2><span style="opacity:calc(1 - var(--lost, 0))">Eight models, the same test</span>${reveal("lost", "My own neural model lost", "span")}</h2><p>Average error score, 1 to 4 weeks ahead. Lower is better. Four shown.</p></div>
<div class="panel body">${bar("Chronos-2", "Needs a server", 23.81, 0, "#a9abb3", DIM)}${bar("LightGBM", "Runs in your browser", 27.08, 1, "#0b7a5c", 1)}${bar("Kulambo-TL", "The neural model I built", 33.29, 2, "#1d5fd1", DIM)}${bar("Seasonal guess", "Same week last year", 63.72, 3, "#c9cad1", DIM)}</div></div>
<div class="card" id="judgment">${reveal("supports", "Supports a health officer's judgment.")}${reveal("replaces", '<span class="soft">Doesn\'t replace it.</span>')}</div>
<div class="card" id="close">${reveal("name", '<div class="name">KULAMBO</div>')}<div class="lines">${reveal("see", "See the estimate.")}${reveal("doubt", "See the doubt.")}${reveal("both", "Share both.")}</div>${reveal("site", ADDRESS).replace('class="in"', 'class="in site"')}</div>
<div class="card" id="chart"><svg viewBox="0 0 1920 1080" font-weight="700"></svg>
<div class="tag" style="opacity:var(--counter, 0)"><small>Dengue cases a week, Quezon City</small><b id="count"></b></div>
<div class="tag words">${reveal("beds", "Beds")}${reveal("kits", "Test kits")}${reveal("people", "People")}</div>
<div class="tag ask in" style="--v:var(--ask, 0)">How far can you trust it?</div>
<div class="tag pair"><div class="in" style="--v:var(--said266, 0);color:#0b7a5c"><small>Forecast</small><b>266</b></div><div class="in" style="--v:var(--real622, 0)"><small>Real</small><b>622</b></div></div>
<div class="tag pair"><div class="in" style="--v:var(--said348, 0);color:#0b7a5c"><small>Forecast</small><b>348</b></div><div class="in" style="--v:var(--real321, 0)"><small>Real</small><b>321</b></div></div></div>`;

const HOST = `<!doctype html><meta charset="utf-8"><style>
@font-face { font-family: Hanken; src: url("${FONTS}"); font-weight: 400 900; }
* { margin: 0; box-sizing: border-box; }
body { width: ${FRAME.width}px; height: ${FRAME.height}px; overflow: hidden; background: #ebebee; color: #0b0b0d; font-family: Hanken; }
body.window { background: #1d5fd1; }
#world { position: absolute; left: 0; top: 0; width: ${PAGE_WIDTH}px; transform-origin: 0 0; }
#frame { position: absolute; inset: 0 auto auto 0; width: ${PAGE_WIDTH}px; overflow: hidden; }
iframe { display: block; border: 0; width: ${PAGE_WIDTH}px; height: 100%; }
#bar { display: none; position: absolute; top: -44px; width: ${PAGE_WIDTH}px; height: 45px; border-radius: 16px 16px 0 0; background: #d9d9de; place-items: center; font-size: 15px; font-weight: 600; color: #50525a; }
#bar span { padding: 4px 90px; border-radius: 99px; background: #ebebee; }
.window #bar { display: grid; }
.window #frame { border-radius: 0 0 16px 16px; }
.window #world::before { content: ""; position: absolute; inset: -44px 0 auto; height: ${WINDOW_HEIGHT + 44}px; border-radius: 16px; box-shadow: 0 24px 60px rgb(11 11 13 / 0.35); }
#notes { position: absolute; left: 0; top: 0; width: ${PAGE_WIDTH}px; height: 1100px; overflow: visible; font-weight: 800; letter-spacing: -0.01em; }
#notes text { paint-order: stroke; stroke: #fff; stroke-width: 6px; stroke-linejoin: round; fill: #0b0b0d; }
#cursor, #ripple { position: absolute; left: 0; top: 0; }
#notes, #cursor, #ripple, #subtitle { pointer-events: none; }
#subtitle { position: absolute; inset: auto 0 46px; display: grid; place-items: center; }
#subtitle span { padding: 12px 30px 15px; border-radius: 16px; background: #0b0b0d; color: #fff; font-size: 42px; font-weight: 600; letter-spacing: -0.005em; white-space: nowrap; }
#subtitle span:empty { display: none; }
#cursor { width: 54px; filter: drop-shadow(0 4px 6px rgb(11 11 13 / 0.35)); transform-origin: 6px 4px; }
#ripple { width: 120px; height: 120px; margin: -60px; border-radius: 50%; border: 6px solid #1d5fd1; }
.scene { background: #ebebee; }
.scene #cursor, .scene #ripple, .scene #wordmark { display: none; }
.scene.blue, .window { background: #1d5fd1; }
.scene #world { display: none; }
.card { display: none; position: absolute; inset: 0; padding: 100px 150px 170px; grid-template-rows: auto 1fr; gap: 50px; }
.card h2 { display: grid; font-size: 84px; font-weight: 800; line-height: 1.06; letter-spacing: -0.03em; }
.card h2 > * { grid-area: 1 / 1; }
.card h2 + p { margin-top: 16px; font-size: 38px; color: #50525a; }
.panel { border-radius: 36px; background: #fff; padding: 48px 60px; }
.in { opacity: var(--v, 0); transform: translateY(calc((1 - var(--v, 0)) * 28px)); }
.blue .card { color: #fff; }
#wordmark { position: absolute; inset: 0; display: grid; place-items: center; color: #fff; font-size: 270px; font-weight: 800; letter-spacing: -0.045em; pointer-events: none; }
#wordmark span { margin-bottom: 120px; }
</style>
<div id="world"><div id="bar"><span>${ADDRESS}</span></div><div id="frame"><iframe src="${SITE}"></iframe></div><svg id="notes"></svg></div>
<div id="wordmark"><span class="in" style="--v:var(--brand)">KULAMBO</span></div><div id="subtitle"><span></span></div><div id="ripple"></div>${SCENES}
<svg id="cursor" viewBox="0 0 27 32"><path d="M3 2v23l6-5.4 3.9 9 4.2-1.8-3.9-8.8H21z" fill="#0b0b0d" stroke="#fff" stroke-width="2" stroke-linejoin="round"/></svg>`;

/** Starts and stops with no jolt: speed and acceleration are both zero at each end. */
const ease = (t) => t ** 3 * (10 - 15 * t + 6 * t * t);
const mix = (a, b, t) => a + (b - a) * t;

const INK = "#0b0b0d";
const GREEN = "#0b7a5c";
const PEAK = 16;
const AFTER_PEAK = 18;

/** One open copy of the site inside the film frame, with a camera, a pointer and drawn labels. */
class Set {
  state = { x: 600, y: 340, s: 1.6, cx: 900, cy: 600, cursor: 0, press: 0, ripple: 0, rest: 1, brand: 0 };
  tweens = [];
  actions = [];
  cues = [];
  busyUntil = Number.NEGATIVE_INFINITY;

  static async openScene(browser, card, isBlue = false) {
    const set = new Set();
    const context = await browser.newContext({ viewport: FRAME, deviceScaleFactor: 2 });
    set.page = await context.newPage();
    await set.page.clock.install();
    await set.page.route("**/film-host", (route) => route.fulfill({ contentType: "text/html", body: HOST }));
    await set.page.goto(new URL("film-host", SITE).href);
    await set.page.evaluate((blue) => {
      document.body.classList.add("scene");
      document.body.classList.toggle("blue", blue);
      return document.fonts.ready;
    }, isBlue);
    set.state.card = card;
    return set;
  }

  static async open(browser, { hash, window = false, height = 1100 }) {
    const set = new Set();
    const context = await browser.newContext({ viewport: FRAME, deviceScaleFactor: 2, reducedMotion: "no-preference" });
    await context.grantPermissions(["clipboard-read", "clipboard-write"]);
    const page = await context.newPage();
    set.page = page;
    await page.clock.install();
    await page.route("**/film-host", (route) => route.fulfill({ contentType: "text/html", body: HOST }));
    await page.goto(new URL("film-host", SITE).href);
    await page.evaluate(
      ([isWindow, h]) => {
        document.body.classList.toggle("window", isWindow);
        document.querySelector("#frame").style.height = `${h}px`;
      },
      [window, window ? WINDOW_HEIGHT : height]
    );
    set.site = page.frames()[1];
    await set.site.waitForSelector(".masthead, header");
    // Visit every page once so each model is loaded before the camera rolls.
    for (const slug of ["what-if", "brief", "outbreak", "forecast"]) await set.go(slug);
    if (hash !== "forecast") await set.go(hash);
    await page.evaluate(() => document.fonts.ready);
    return set;
  }

  async go(hash) {
    await this.site.evaluate((h) => void (location.hash = h), hash);
    await this.page.waitForTimeout(700);
    await this.site.waitForFunction(() => !document.querySelector(".chart-placeholder"));
    await this.site.waitForSelector(hash === "start" ? ".start" : ".view:not([data-closing]) .summary");
  }

  live = (selector) => this.site.locator(`.view:not([data-closing]) ${selector}`);
  box = (locator) => locator.evaluate((el) => el.getBoundingClientRect().toJSON());
  press = (locator) => locator.evaluate((el) => el.click());

  dots(name) {
    return this.live(`.${name}`).evaluateAll((all) =>
      all.map((el) => el.getBoundingClientRect()).map((r) => ({ x: r.x + r.width / 2, y: r.y + r.height / 2 }))
    );
  }

  css(text) {
    return this.site.evaluate((t) => document.head.appendChild(document.createElement("style")).append(t), text);
  }

  /** Adds a label group in page coordinates. Its opacity is animated through state[id]. */
  async note(id, svg) {
    this.state[id] = 0;
    await this.page.evaluate(([i, s]) => document.querySelector("#notes").insertAdjacentHTML("beforeend", `<g id="${i}">${s}</g>`), [id, svg]);
  }

  move(start, end, target) {
    this.tweens.push({ start, end, target });
  }

  /** One camera move. Two may never overlap, so the picture always comes to rest in between. */
  look(start, end, target) {
    if (this.tweens.some((t) => t.camera && start < t.end && end > t.start)) throw new Error(`Camera moves overlap at ${start}`);
    this.tweens.push({ start, end, target, camera: true });
  }

  at(time, run) {
    this.actions.push({ time, run });
  }

  cue(time, sound) {
    this.cues.push({ time, sound });
  }

  show(id, time, sound) {
    this.move(time, time + 0.55, { [id]: 1 });
    if (sound) this.cue(time, sound);
  }

  hide(time, ...ids) {
    this.move(time, time + 0.35, Object.fromEntries(ids.map((id) => [id, 0])));
  }

  /** Moves the pointer to a control in time to press it at the given second. */
  click(time, locator, travel = 1.1) {
    this.cue(time + 0.07, "click");
    this.at(time - travel - 0.04, async () => {
      const box = await this.box(locator());
      this.move(time - travel, time, { cx: box.x + box.width / 2, cy: box.y + box.height / 2 });
    });
    this.move(time, time + 0.09, { press: 1 });
    this.at(time + 0.07, async () => {
      const { left, top } = this.project(this.state.cx, this.state.cy);
      await this.page.mouse.click(left, top);
      this.state.ripple = 0.001;
      this.move(time + 0.07, time + 0.5, { ripple: 1 });
    });
    this.move(time + 0.1, time + 0.22, { press: 0 });
  }

  project(x, y) {
    return { left: FRAME.width / 2 + (x - this.state.x) * this.state.s, top: CENTER_Y + (y - this.state.y) * this.state.s };
  }

  async paint(subtitle) {
    const s = this.state;
    const pointer = this.project(s.cx, s.cy);
    await this.page.evaluate(
      ({ s, p, mid, subtitle }) => {
        const $ = (selector) => document.querySelector(selector);
        $("#world").style.transform = `translate(${mid.x}px, ${mid.y}px) scale(${s.s}) translate(${-s.x}px, ${-s.y}px)`;
        $("#cursor").style.transform = `translate(${p.left - 6}px, ${p.top - 4}px) scale(${1 - 0.18 * s.press})`;
        $("#cursor").style.opacity = s.cursor;
        $("#ripple").style.transform = `translate(${p.left}px, ${p.top}px) scale(${s.ripple})`;
        $("#ripple").style.opacity = s.ripple > 0 && s.ripple < 1 ? 1 - s.ripple : 0;
        $("#subtitle span").textContent = subtitle;
        for (const [name, value] of Object.entries(s)) document.body.style.setProperty(`--${name}`, value);
        for (const card of document.querySelectorAll(".card")) {
          const opacity = s.card === card.id ? 1 : 0;
          card.style.display = opacity > 0 ? "grid" : "none";
        }
        for (const note of document.querySelectorAll("#notes g[id]")) note.style.opacity = s[note.id];
      },
      { s, p: pointer, mid: { x: FRAME.width / 2, y: CENTER_Y }, subtitle }
    );
    if (s.card === "chart") await this.page.evaluate(drawChart, { s, weeks: WEEKS });
    await this.site?.evaluate((rest) => document.documentElement.style.setProperty("--rest", rest), s.rest);
    if (s.cursor > 0.5) await this.page.mouse.move(pointer.left, pointer.top);
  }

  async film(from, to, onFrame) {
    await this.page.mouse.move(2, 2);
    await this.page.clock.pauseAt(Date.now() + 60_000);
    const count = Math.round((to - from) * FPS);
    let before = "";
    let image = null;
    for (let i = 0; i < count; i += 1) {
      const now = from + i / FPS;
      for (const action of this.actions.filter((a) => !a.done && a.time <= now)) {
        action.done = true;
        await action.run();
        this.busyUntil = now + SETTLE;
      }
      for (const tween of this.tweens) {
        if (now < tween.start || tween.done) continue;
        tween.from ??= Object.fromEntries(Object.keys(tween.target).map((k) => [k, this.state[k]]));
        const t = Math.min(1, (now - tween.start) / (tween.end - tween.start));
        for (const [k, v] of Object.entries(tween.target)) this.state[k] = mix(tween.from[k], v, ease(t));
        tween.done = t === 1;
      }
      const subtitle = SUBTITLES.find(([start, end]) => start <= now && now < end)?.[2] ?? "";
      const step = Math.round(((i + 1) * 1000) / FPS) - Math.round((i * 1000) / FPS);
      const after = JSON.stringify([this.state, subtitle]);
      const isStill = image !== null && after === before && now > this.busyUntil;
      before = after;
      if (!isStill) {
        await this.paint(subtitle);
        await this.page.clock.runFor(step);
        // CSS transitions ignore the fake clock, so hold each one and move it by the length of a frame.
        await this.site?.evaluate((ms) => {
          for (const animation of document.getAnimations()) {
            animation.pause();
            const next = (animation.currentTime ?? 0) + ms;
            if (next >= animation.effect.getComputedTiming().endTime) animation.finish();
            else animation.currentTime = next;
          }
        }, step);
      }
      image = await onFrame(i, this.page, isStill ? image : null);
    }
  }
}

/** Real weekly cases and the forecast made two weeks before each, as shown on the Outbreak page. */
const REPLAY = fileURLToPath(new URL("../public/data/feb2025_replay_trace.json", import.meta.url));
const WEEKS = JSON.parse(readFileSync(REPLAY, "utf8")).weeks.map((week) => {
  const { q10, q50, q90 } = week.forecasts.lightgbm.h2.quantiles;
  return { start: week.target_period_start, real: week.actual_dc_qc, low: q10, said: q50, high: q90 };
});

/** Runs in the film page: draws the full-frame chart for the current state. */
function drawChart({ s, weeks }) {
  const x = (i) => 150 + i * 57.86;
  const y = (v) => 860 - (v / 700) * 540;
  const at = (i, key) => {
    const a = weeks[Math.floor(i)][key];
    const b = weeks[Math.min(weeks.length - 1, Math.floor(i) + 1)][key];
    return a + (b - a) * (i % 1);
  };
  const path = (key, end) => {
    const points = weeks.slice(0, Math.floor(end) + 1).map((w, i) => `${x(i)} ${y(w[key])}`);
    return `M${[...points, `${x(end)} ${y(at(end, key))}`].join("L")}`;
  };
  const last = weeks.length - 1;
  const months = weeks.flatMap((w, i) => {
    const month = w.start.slice(5, 7);
    return i === 0 || weeks[i - 1].start.slice(5, 7) === month ? [] : [[i, new Date(w.start).toLocaleString("en-US", { month: "short", timeZone: "UTC" }) + (month === "01" ? " 2025" : "")]];
  });
  const band = `${path("high", last)}L${weeks.map((w, i) => `${x(i)} ${y(w.low)}`).reverse().join("L")}Z`;
  const ringAt = (i, key, color, opacity) => `<circle cx="${x(i)}" cy="${y(weeks[i][key])}" r="17" fill="none" stroke="${color}" stroke-width="5" opacity="${opacity}"/>`;
  const span = s.span ?? 0;
  document.querySelector("#chart svg").innerHTML = `
    <path d="M150 860H1770" stroke="#c9cad1" stroke-width="3"/>
    ${months.map(([i, name]) => `<text x="${x(i)}" y="908" font-size="30" font-weight="600" fill="#50525a" text-anchor="middle">${name}</text>`).join("")}
    <rect x="${x(s.week ?? 16) - 30}" y="330" width="60" height="530" rx="14" fill="#d9d9de" opacity="${(s.focus ?? 0) * 0.7}"/>
    <g opacity="${s.forecast ?? 0}"><path d="${band}" fill="#0b7a5c" opacity="0.2"/><path d="${path("said", last)}" fill="none" stroke="#0b7a5c" stroke-width="7" stroke-dasharray="20 12" stroke-linejoin="round"/></g>
    <path d="${path("real", s.draw)}" fill="none" stroke="#0b0b0d" stroke-width="8" stroke-linejoin="round" stroke-linecap="round"/>
    <circle cx="${x(s.draw)}" cy="${y(at(s.draw, "real"))}" r="14" fill="#0b0b0d" opacity="${s.draw < last ? 1 : 0}"/>
    <g opacity="${span}"><path d="M${x(14)} 742v18H${x(16)}v-18" fill="none" stroke="#1d5fd1" stroke-width="6"/><text x="${x(15)}" y="812" font-size="44" font-weight="800" fill="#1d5fd1" text-anchor="middle">2 weeks</text></g>
    <path d="M${x(16)} ${y(weeks[16].said) - 20}V${y(weeks[16].real) + 20}" stroke="#1d5fd1" stroke-width="6" stroke-dasharray="14 11" opacity="${s.real622 ?? 0}"/>
    ${ringAt(16, "said", "#0b7a5c", s.said266 ?? 0)}${ringAt(16, "real", "#0b0b0d", s.real622 ?? 0)}${ringAt(18, "said", "#0b7a5c", s.said348 ?? 0)}${ringAt(18, "real", "#0b0b0d", s.real321 ?? 0)}
    <text x="1770" y="150" font-size="30" font-weight="600" fill="#50525a" text-anchor="end" opacity="${s.focus ?? 0}">Forecasts made two weeks ahead</text>
    <text x="1770" y="190" font-size="30" font-weight="600" fill="#50525a" text-anchor="end" opacity="${s.focus ?? 0}">by LightGBM without weather data</text>`;
  document.querySelector("#count").textContent = Math.round(weeks[Math.floor(s.draw + 0.001)].real);
}

const label = (x, y, text, { size = 22, color = INK, anchor = "start" } = {}) =>
  `<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" style="fill:${color}">${text}</text>`;
/** Leaves only the working part of a page, so each shot shows one thing. */
const ISOLATE = `header, .archive-strip, .view-header, footer:not(.brief *), .stage ~ * { display: none !important }
.stage > :not(.summary) { opacity: var(--rest, 1) }`;

const PAGE = { x: 600, y: 420, s: 1.6 };
const WINDOW = { x: 600, y: 345, s: 1.2 };

/** Start and end in voice seconds. Numbers are written as figures, the way the site shows them. */
const SUBTITLES = [
  [0, 2.46, "In early 2025, dengue cases in Quezon City"],
  [3.3, 5.15, "went from 291 a week"],
  [5.15, 7.2, "to 622."],
  [7.4, 8.85, "It took just two weeks."],
  [9.4, 11.95, "That's very little time to prepare beds,"],
  [11.95, 13.55, "test kits and people."],
  [14.35, 16.05, "So I built Kulambo."],
  [16.15, 17.95, "It estimates the city's dengue cases"],
  [17.95, 20.85, "for each of the next eight weeks, right in your browser."],
  [21.75, 22.6, "Take week eight."],
  [22.9, 25.35, "The best estimate is 109 cases."],
  [25.7, 28.55, "The likely range is 57 to 140."],
  [28.9, 31.5, "You see the number, and how unsure it is."],
  [32.2, 35.3, "Now, what if recent cases had been 30% higher?"],
  [35.65, 38.2, "One click, and the whole forecast updates."],
  [38.95, 40.15, "When you're ready to share,"],
  [40.15, 42.25, "get a brief in English or Tagalog."],
  [42.75, 45.5, "Every number is checked against the forecast before you copy it."],
  [46.1, 48.1, "Under the hood is LightGBM."],
  [48.4, 49.78, "That's 40 small models,"],
  [49.78, 51.95, "with 4,000 decision trees."],
  [52.35, 55.2, "They read past cases, weather and the time of year."],
  [56.05, 58.45, "To test it fairly, I fixed the rules first."],
  [58.8, 60.25, "Then I ran the test once,"],
  [60.25, 62.45, "on 2024 and 2025."],
  [62.95, 65.25, "Each forecast saw only the weeks before it."],
  [65.95, 67.55, "I also built my own neural model."],
  [68.05, 68.85, "It lost."],
  [69.25, 70.95, "So the site runs LightGBM,"],
  [70.95, 72.9, "the best scorer that fits in a browser."],
  [73.7, 75.3, "So how far can you trust it?"],
  [75.95, 77.95, "Two weeks ahead, it missed the peak."],
  [78.1, 79.8, "It said 266."],
  [80.1, 81.95, "The real count was 622."],
  [82.7, 84.65, "Two weeks after that, it came close."],
  [84.95, 87.9, "348 forecast, 321 real."],
  [88.6, 91.35, "That's why Kulambo supports a health officer's judgment."],
  [91.5, 92.55, "It doesn't replace it."],
  [93.35, 95.55, "What you see today is a research prototype,"],
  [95.55, 97.7, "with data up to the end of 2025."],
  [98.2, 100.8, "To run live, it needs current weekly case reports."],
  [101.55, 102.25, "Kulambo."],
  [102.55, 103.5, "See the estimate,"],
  [103.5, 104.35, "see the doubt,"],
  [104.35, 105.35, "and share both."],
  [105.85, 108.4, "Try it at kulambo.pages.dev"],
];

async function isolated(browser, hash) {
  const set = await Set.open(browser, { hash });
  await set.css(ISOLATE);
  await set.page.waitForTimeout(300);
  const stage = await set.box(set.live(".stage"));
  /** Camera positions are measured from the top of the working part. */
  set.from = (x, y, s) => ({ x, y: stage.y + y, s });
  return set;
}

const SHOTS = [
  {
    name: "rise",
    chapter: "The outbreak",
    from: -LEAD_IN,
    to: 13.95,
    async build(browser) {
      const set = await Set.openScene(browser, "chart");
      Object.assign(set.state, { draw: 0, counter: 1, span: 0, beds: 0, kits: 0, people: 0 });
      set.move(-0.5, 4.1, { draw: 14 });
      set.move(5.1, 6.3, { draw: 16 });
      set.cue(6.2, "peak");
      set.show("span", 7.8);
      set.hide(10, "counter");
      set.show("beds", 11.05, "pop");
      set.show("kits", 12, "pop");
      set.show("people", 12.9, "pop");
      return set;
    },
  },
  {
    name: "meet",
    chapter: "Forecast",
    from: 13.95,
    to: 21.3,
    async build(browser) {
      const set = await Set.open(browser, { hash: "forecast", window: true });
      const week = (n) => set.live(".segment").nth(n - 1);
      const [first, last] = [await set.box(week(1)), await set.box(week(8))];
      const y = first.y + first.height / 2 + 6;
      Object.assign(set.state, WINDOW, { y: -520, cx: first.x + 22, cy: y });
      set.show("brand", 14.9);
      set.hide(16.1, "brand");
      set.cue(16.3, "sweep");
      set.look(16.2, 17.9, WINDOW);
      set.move(17.5, 17.9, { cursor: 1 });
      set.move(18, 20, { cx: last.x + 22, cy: y });
      for (let n = 2; n <= 8; n += 1) {
        const time = 18.4 + (n - 2) * 0.21;
        set.at(time, () => set.press(week(n)));
        set.cue(time, "tick");
      }
      return set;
    },
  },
  {
    name: "estimate",
    from: 21.3,
    to: 31.85,
    async build(browser) {
      const set = await isolated(browser, "forecast");
      await set.press(set.live(".segment").last());
      await set.page.waitForTimeout(700);
      const value = (await set.live(".figure-value").textContent()).match(/\d+/)[0];
      const range = (await set.live(".facts dd").first().textContent()).trim();
      if (value !== "109" || range !== "57 to 140") throw new Error(`Week eight now reads ${value}, ${range}. Update the script.`);
      const dot = (await set.dots("dot-median")).at(-1);
      const fan = await set.live(".chart-frame").evaluate((frame) => {
        const path = frame.querySelector(".fan");
        const all = path.getAttribute("d").match(/-?[\d.]+/g).map(Number);
        const points = [];
        for (let i = 0; i < all.length; i += 2) points.push({ x: all[i], y: all[i + 1] });
        const right = Math.max(...points.map((p) => p.x));
        const ys = points.filter((p) => right - p.x < 0.5).map((p) => p.y);
        const top = path.ownerSVGElement.getBoundingClientRect().y;
        return { high: top + Math.min(...ys), low: top + Math.max(...ys) };
      });
      const x = dot.x + 12;
      await set.note(
        "band",
        `<path d="M${x} ${fan.high}h7V${fan.low}h-7" fill="none" stroke="${GREEN}" stroke-width="2.5"/>` +
          label(x + 14, fan.high + 5, "140", { color: GREEN, size: 18 }) + label(x + 14, fan.low + 9, "57", { color: GREEN, size: 18 })
      );
      Object.assign(set.state, set.from(998, 200, 2.2), { rest: 0 });
      set.look(24.9, 26.7, set.from(760, 236, 1.85));
      set.move(25.1, 26.5, { rest: 1 });
      set.show("band", 27.1, "pop");
      return set;
    },
  },
  {
    name: "what-if",
    chapter: "What if",
    from: 31.85,
    to: 38.55,
    async build(browser) {
      const set = await isolated(browser, "what-if");
      Object.assign(set.state, set.from(600, 240, 1.62), { cx: 330, cy: set.from(0, 250, 1).y, cursor: 1 });
      set.click(35.85, () => set.live(".button-row .button").first(), 1.7);
      set.move(36.9, 37.4, { cursor: 0 });
      return set;
    },
  },
  {
    name: "brief",
    chapter: "Brief",
    from: 38.55,
    to: 45.7,
    async build(browser) {
      const set = await isolated(browser, "brief");
      Object.assign(set.state, set.from(430, 205, 2.15), { cx: 420, cy: set.from(0, 150, 1).y, cursor: 1 });
      set.click(41.35, () => set.live(".segment").last(), 1.2);
      set.look(42, 43.7, set.from(600, 240, 1.62));
      set.click(44.85, () => set.live(".receipt-foot .button"), 1.5);
      set.cue(45.05, "done");
      return set;
    },
  },
  {
    name: "model",
    chapter: "The model",
    from: 45.7,
    to: 55.6,
    async build(browser) {
      const set = await Set.openScene(browser, "model");
      Object.assign(set.state, { grid: 0, trees: 0, cases: 0, weather: 0, season: 0 });
      set.move(47.6, 50, { grid: 1 });
      set.show("trees", 50.1, "pop");
      set.show("cases", 52.6, "pop");
      set.show("weather", 53.7, "pop");
      set.show("season", 54.4, "pop");
      return set;
    },
  },
  {
    name: "split",
    from: 55.6,
    to: 65.5,
    async build(browser) {
      const set = await Set.openScene(browser, "split");
      Object.assign(set.state, { rules: 0, train: 0, tune: 0, held: 0, refit: 0 });
      set.show("rules", 55.7);
      set.show("train", 56.3);
      set.show("tune", 57.4);
      set.show("held", 60.35, "pop");
      set.show("refit", 63);
      return set;
    },
  },
  {
    name: "result",
    from: 65.5,
    to: 73.3,
    async build(browser) {
      const set = await Set.openScene(browser, "result");
      Object.assign(set.state, { bars: 0, lost: 0, winner: 0 });
      set.move(65.7, 68, { bars: 1 });
      set.show("lost", 68.05, "drop");
      set.show("winner", 69.8);
      return set;
    },
  },
  {
    name: "test",
    chapter: "Its limits",
    from: 73.3,
    to: 88.2,
    async build(browser) {
      const set = await Set.openScene(browser, "chart");
      Object.assign(set.state, { draw: WEEKS.length - 1, forecast: 0, focus: 0, week: PEAK, ask: 0, said266: 0, real622: 0, said348: 0, real321: 0 });
      set.show("ask", 73.7);
      set.move(74, 75.6, { forecast: 1 });
      set.hide(77.4, "ask");
      set.move(76.6, 77.2, { focus: 1 });
      set.show("said266", 78.3, "pop");
      set.show("real622", 80.6, "peak");
      set.hide(82.2, "said266", "real622");
      set.move(82.4, 83.6, { week: AFTER_PEAK });
      set.show("said348", 84.95, "pop");
      set.show("real321", 86.35, "pop");
      return set;
    },
  },
  {
    name: "judgment",
    from: 88.2,
    to: 92.95,
    async build(browser) {
      const set = await Set.openScene(browser, "judgment");
      Object.assign(set.state, { supports: 0, replaces: 0 });
      set.show("supports", 88.35);
      set.show("replaces", 91.4);
      return set;
    },
  },
  {
    name: "prototype",
    from: 92.95,
    to: 101.1,
    async build(browser) {
      const set = await Set.open(browser, { hash: "forecast" });
      const date = await set.live(".view-header p").evaluate((p) => {
        const walker = document.createTreeWalker(p, NodeFilter.SHOW_TEXT);
        const spots = [];
        while (walker.nextNode()) for (let i = 0; i < walker.currentNode.length; i += 1) spots.push([walker.currentNode, i]);
        const start = p.textContent.indexOf("Dec 31, 2025");
        const range = document.createRange();
        range.setStart(...spots[start]);
        range.setEnd(spots[start + 11][0], spots[start + 11][1] + 1);
        return range.getBoundingClientRect().toJSON();
      });
      await set.note("date", `<path d="M${date.x} ${date.bottom + 2}H${date.right}" stroke="#1d5fd1" stroke-width="3" stroke-linecap="round"/>`);
      Object.assign(set.state, PAGE);
      set.look(93.6, 95.8, { x: 470, y: 270, s: 2.05 });
      set.show("date", 96.4, "pop");
      return set;
    },
  },
  {
    name: "close",
    from: 101.1,
    to: 112,
    async build(browser) {
      const set = await Set.openScene(browser, "close", true);
      Object.assign(set.state, { name: 0, see: 0, doubt: 0, both: 0, site: 0 });
      set.show("name", 101.5);
      set.show("see", 102.6);
      set.show("doubt", 103.55);
      set.show("both", 104.5);
      set.show("site", 105.9, "done");
      return set;
    },
  },
];

async function run(args) {
  const ffmpeg = spawn("ffmpeg", ["-loglevel", "error", "-y", ...args], { stdio: ["ignore", "inherit", "inherit"] });
  const [code] = await once(ffmpeg, "close");
  if (code !== 0) throw new Error(`ffmpeg exited with ${code}`);
}

/** Where each shot begins in the finished film, in seconds. */
const STARTS = [];
for (const [i, shot] of SHOTS.entries()) STARTS[i] = i === 0 ? 0 : STARTS[i - 1] + SHOTS[i - 1].to - SHOTS[i - 1].from;
const LENGTH = STARTS.at(-1) + SHOTS.at(-1).to - SHOTS.at(-1).from;

/** Each shot also films half of the blend on either side of it. */
function spanOf(index) {
  const { from, to } = SHOTS[index];
  return { from: index === 0 ? from : from - BLEND / 2, to: index === SHOTS.length - 1 ? to : to + BLEND / 2 };
}

async function filmShot(index) {
  const shot = SHOTS[index];
  const { from, to } = spanOf(index);
  const browser = await chromium.launch();
  const set = await shot.build(browser);
  const cues = set.cues.map(({ time, sound }) => ({ time: Number((STARTS[index] + time - shot.from).toFixed(3)), sound }));
  writeFileSync(`${WORK}/${shot.name}.cues.json`, JSON.stringify(cues));
  if (SHEET) {
    await set.film(from, to, async (i, page) => {
      if (i % FPS === FPS / 2) await page.screenshot({ path: `${WORK}/still-${String(index).padStart(2, "0")}-${String(i).padStart(4, "0")}.jpg`, type: "jpeg", quality: 85, scale: "css" });
      return null;
    });
  } else {
    // Filmed at twice the size and reduced, so slow moves stay smooth instead of snapping to pixels.
    const encoder = spawn(
      "ffmpeg",
      ["-loglevel", "error", "-y", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", String(FPS), "-i", "-", "-vf", `scale=${FRAME.width}:${FRAME.height}:in_range=pc:in_color_matrix=bt601:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p`, "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", `${WORK}/${shot.name}.mp4`],
      { stdio: ["pipe", "inherit", "inherit"] }
    );
    await set.film(from, to, async (_, page, last) => {
      const image = last ?? (await page.screenshot({ type: "jpeg", quality: 94 }));
      if (!encoder.stdin.write(image)) await once(encoder.stdin, "drain");
      return image;
    });
    encoder.stdin.end();
    const [code] = await once(encoder, "close");
    if (code !== 0) throw new Error(`ffmpeg exited with ${code}`);
  }
  await browser.close();
  console.log(`Filmed ${shot.name}`);
}

const stamp = (t) => new Date(Math.round(t * 1000)).toISOString().slice(11, 23).replace(".", ",");

/** The subtitle file, and the chapters and full sentences the home page shows beside the video. */
function writeText() {
  const srt = SUBTITLES.map(([start, end, text], i) => `${i + 1}\n${stamp(start + LEAD_IN)} --> ${stamp(end + LEAD_IN)}\n${text}\n`);
  writeFileSync(`${VOICE_DIR}kulambo-demo.srt`, srt.join("\n"));
  // Chapters begin once the blend from the previous shot is over.
  const chapters = SHOTS.flatMap(({ chapter }, i) =>
    chapter ? [{ label: chapter, start: i === 0 ? 0 : Number((STARTS[i] + BLEND / 2).toFixed(2)) }] : []
  );
  const captions = SUBTITLES.map(([, , text]) => text).join(" ").split(/(?<=[.?!]) (?=[A-Z0-9])/);
  writeFileSync(DEMO_DATA, `${JSON.stringify({ duration: Number(LENGTH.toFixed(2)), chapters, captions }, null, 2)}\n`);
}

mkdirSync(WORK, { recursive: true });
const longestFirst = SHOTS.map((_, i) => i)
  .filter((i) => !ONLY || ONLY.includes(SHOTS[i].name))
  .sort((a, b) => SHOTS[b].to - SHOTS[b].from - (SHOTS[a].to - SHOTS[a].from));
await Promise.all(
  Array.from({ length: WORKERS }, async () => {
    while (longestFirst.length > 0) await filmShot(longestFirst.shift());
  })
);

if (!SHEET) {
  const graph = SHOTS.map((_, i) => `[${i}:v]settb=1/${FPS},fps=${FPS}[v${i}]`);
  let last = "v0";
  for (let i = 1; i < SHOTS.length; i += 1) {
    graph.push(`[${last}][v${i}]xfade=transition=fade:duration=${BLEND}:offset=${(STARTS[i] - BLEND / 2).toFixed(3)}[c${i}]`);
    last = `c${i}`;
  }
  graph.push(`[${last}]fade=t=out:st=${LENGTH - 0.8}:d=0.8,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709[video]`);
  await run([
    ...SHOTS.flatMap((shot) => ["-i", `${WORK}/${shot.name}.mp4`]),
    ...["-filter_complex", graph.join(";"), "-map", "[video]", "-c:v", "libx264", "-preset", "medium", "-crf", "19"],
    ...["-pix_fmt", "yuv420p", "-movflags", "+faststart", `${WORK}/picture.mp4`],
  ]);
  const cues = SHOTS.flatMap((shot) => JSON.parse(readFileSync(`${WORK}/${shot.name}.cues.json`, "utf8")));
  writeFileSync(`${WORK}/cues.json`, JSON.stringify({ length: LENGTH, leadIn: LEAD_IN, cues }));
  writeText();
  console.log(`Cut ${LENGTH.toFixed(1)}s`);
}
