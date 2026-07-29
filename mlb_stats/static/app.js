const COLOR1 = "crimson";
const COLOR2 = "steelblue";

// Horizontal legend below the chart instead of Plotly's default vertical
// legend on the right, which eats horizontal space the chart needs on
// narrow/mobile viewports.
const HORIZONTAL_LEGEND = {
  orientation: "h",
  x: 0.5,
  xanchor: "center",
  y: -0.18,
  yanchor: "top",
};

const statSelect = document.getElementById("stat");
const errorEl = document.getElementById("error");
const chartEl = document.getElementById("chart");
const tableContainer = document.getElementById("tableContainer");

// The registry is fetched once; the Pitching and Batting tabs each show
// only their own group, so the dropdown no longer needs a "(pitching)"
// suffix to disambiguate.
let allStats = {};
const DEFAULT_STAT_FOR_GROUP = { pitching: "era", batting: "avg" };

function populateStatSelect(group) {
  statSelect.innerHTML = "";
  for (const [key, info] of Object.entries(allStats)) {
    if (info.group !== group) continue;
    const option = document.createElement("option");
    option.value = key;
    option.textContent = info.label;
    if (key === DEFAULT_STAT_FOR_GROUP[group]) option.selected = true;
    statSelect.appendChild(option);
  }
}

async function loadStats() {
  allStats = await fetch("/api/stats").then((r) => r.json());
  populateStatSelect(activeMode());
}

function showError(message) {
  errorEl.textContent = message || "";
}

// plotSingle/plotCompare serve both the Pitching/Batting tabs and the
// Standings tab's team win% view, and each has its own "show table"
// checkbox. Only one field group is ever visible, so the active mode
// decides which one is authoritative.
function statTableEnabled() {
  const id = activeMode() === "standings" ? "teamShowTable" : "showTable";
  return document.getElementById(id).checked;
}

// Mask a cumulative series wherever the paired rolling value is null,
// so a noisy small-sample cumulative value early in the season doesn't
// dominate the y-axis in comparison mode (mirrors the CLI's --show-cumulative
// behavior).
function maskedCumulative(records) {
  return records.map((r) => (r.rolling === null ? null : r.cumulative));
}

function buildSingleTraces(records, label, showCumulative, window) {
  const traces = [
    {
      x: records.map((r) => r.date),
      y: records.map((r) => r.rolling),
      name: `Rolling ${window}-game ${label}`,
      mode: "lines",
      line: { color: COLOR1, width: 3 },
      text: records.map((r) => r.opponent),
      hovertemplate: "%{x}<br>%{text}<br>%{y:.3f}<extra>Rolling</extra>",
    },
  ];
  if (showCumulative) {
    traces.push({
      x: records.map((r) => r.date),
      y: records.map((r) => r.cumulative),
      name: `Season cumulative ${label}`,
      mode: "lines",
      line: { color: "gray", width: 1.5, dash: "dot" },
      opacity: 0.6,
      hovertemplate: "%{x}<br>%{y:.3f}<extra>Cumulative</extra>",
    });
  }
  return traces;
}

// Builds a player's rolling (+ optional cumulative) traces, routed to a
// given subplot via axisIds ({xaxis, yaxis}, Plotly ids like "x"/"y2").
function buildComparisonTraces(records, name, color, showCumulative, axisIds) {
  const traces = [
    {
      x: records.map((r) => r.date),
      y: records.map((r) => r.rolling),
      name,
      mode: "lines",
      line: { color, width: 3 },
      text: records.map((r) => r.opponent),
      hovertemplate: "%{x}<br>%{text}<br>%{y:.3f}<extra>" + name + "</extra>",
      xaxis: axisIds.xaxis,
      yaxis: axisIds.yaxis,
    },
  ];
  if (showCumulative) {
    traces.push({
      x: records.map((r) => r.date),
      y: maskedCumulative(records),
      name: `${name} season cumulative`,
      mode: "lines",
      line: { color, width: 1.5, dash: "dot" },
      opacity: 0.5,
      hovertemplate: "%{x}<br>%{y:.3f}<extra>" + name + " cumulative</extra>",
      xaxis: axisIds.xaxis,
      yaxis: axisIds.yaxis,
    });
  }
  return traces;
}

// Player1's PER-GAME value minus player2's, reindexed onto the union of
// both players' game dates with forward-fill (mirrors the CLI's
// _reindexed_game_diff in plots.py). Built from each game's own value
// rather than the rolling line, so a spike is one real game instead of
// something smeared across a window; the rolling lines above already
// give the smoothed view.
function computeDiff(records1, records2) {
  const map1 = new Map(records1.map((r) => [r.date, r.game]));
  const map2 = new Map(records2.map((r) => [r.date, r.game]));
  const allDates = Array.from(new Set([...map1.keys(), ...map2.keys()])).sort();

  let last1 = null;
  let last2 = null;
  const diff = [];
  for (const d of allDates) {
    if (map1.has(d) && map1.get(d) !== null) last1 = map1.get(d);
    if (map2.has(d) && map2.get(d) !== null) last2 = map2.get(d);
    diff.push(last1 !== null && last2 !== null ? last1 - last2 : null);
  }
  return { dates: allDates, diff };
}

// Diff panel as a black reference line plus two "fill to zero" traces
// (one clipped to the positive side in color1, one to the negative side
// in color2) -- mirrors the CLI's two fill_between calls plus its plot line.
function buildDiffTraces(dates, diff, color1, color2, axisIds) {
  const positive = diff.map((v) => (v === null ? null : Math.max(v, 0)));
  const negative = diff.map((v) => (v === null ? null : Math.min(v, 0)));

  return [
    {
      x: dates, y: positive, mode: "none", fill: "tozeroy",
      fillcolor: withAlpha(color1, 0.3), showlegend: false, hoverinfo: "skip",
      xaxis: axisIds.xaxis, yaxis: axisIds.yaxis,
    },
    {
      x: dates, y: negative, mode: "none", fill: "tozeroy",
      fillcolor: withAlpha(color2, 0.3), showlegend: false, hoverinfo: "skip",
      xaxis: axisIds.xaxis, yaxis: axisIds.yaxis,
    },
    {
      x: dates, y: diff, mode: "lines", line: { color: "black", width: 1 },
      showlegend: false, hovertemplate: "%{x}<br>%{y:.3f}<extra>Per-game diff</extra>",
      xaxis: axisIds.xaxis, yaxis: axisIds.yaxis,
    },
  ];
}

function withAlpha(cssColor, alpha) {
  const named = { crimson: "220,20,60", steelblue: "70,130,180" };
  return `rgba(${named[cssColor] || "0,0,0"},${alpha})`;
}

// Computes subplot axis ids/domains for every (layout, showDiff) combo, plus
// title annotations for the per-panel names shown in stacked/side-by-side.
// Mirrors the exact gridspec layout in plots.py's plot_stat_comparison.
function computeComparisonLayout(layoutMode, showDiff, name1, name2) {
  const annotations = [];
  let axes = {};
  const plotlyLayout = {};

  const annotate = (text, x, y) => annotations.push({
    text, x, y, xref: "paper", yref: "paper", showarrow: false,
    xanchor: "center", yanchor: "bottom", font: { size: 13 },
  });

  if (layoutMode === "stacked") {
    const p1Y = showDiff ? [0.70, 1] : [0.55, 1];
    const p2Y = showDiff ? [0.38, 0.62] : [0, 0.45];
    const diffY = [0, 0.22];

    axes = { p1: { xaxis: "x", yaxis: "y" }, p2: { xaxis: "x2", yaxis: "y2" } };
    plotlyLayout.xaxis = { domain: [0, 1], anchor: "y" };
    plotlyLayout.yaxis = { domain: p1Y };
    plotlyLayout.xaxis2 = { domain: [0, 1], anchor: "y2", matches: "x" };
    plotlyLayout.yaxis2 = { domain: p2Y };
    annotate(name1, 0.5, p1Y[1]);
    annotate(name2, 0.5, p2Y[1]);

    if (showDiff) {
      axes.diff = { xaxis: "x3", yaxis: "y3" };
      plotlyLayout.xaxis3 = { domain: [0, 1], anchor: "y3", matches: "x", title: "Date" };
      plotlyLayout.yaxis3 = { domain: diffY };
    } else {
      plotlyLayout.xaxis2.title = "Date";
    }
  } else if (layoutMode === "side-by-side") {
    const mainY = showDiff ? [0.34, 1] : [0, 1];
    const gap = 0.06;
    const p1X = [0, (1 - gap) / 2];
    const p2X = [(1 - gap) / 2 + gap, 1];

    axes = { p1: { xaxis: "x", yaxis: "y" }, p2: { xaxis: "x2", yaxis: "y2" } };
    plotlyLayout.xaxis = { domain: p1X, anchor: "y" };
    plotlyLayout.yaxis = { domain: mainY };
    plotlyLayout.xaxis2 = { domain: p2X, anchor: "y2" };
    plotlyLayout.yaxis2 = { domain: mainY, matches: "y" };
    annotate(name1, (p1X[0] + p1X[1]) / 2, mainY[1]);
    annotate(name2, (p2X[0] + p2X[1]) / 2, mainY[1]);

    if (showDiff) {
      axes.diff = { xaxis: "x3", yaxis: "y3" };
      plotlyLayout.xaxis3 = { domain: [0, 1], anchor: "y3", title: "Date" };
      plotlyLayout.yaxis3 = { domain: [0, 0.22] };
    } else {
      plotlyLayout.xaxis2.title = "Date";
    }
  } else {
    // overlay
    const mainY = showDiff ? [0.34, 1] : [0, 1];
    axes = { p1: { xaxis: "x", yaxis: "y" }, p2: { xaxis: "x", yaxis: "y" } };
    plotlyLayout.xaxis = { domain: [0, 1], anchor: "y", title: "Date" };
    plotlyLayout.yaxis = { domain: mainY };

    if (showDiff) {
      axes.diff = { xaxis: "x2", yaxis: "y2" };
      plotlyLayout.xaxis2 = { domain: [0, 1], anchor: "y2", matches: "x", title: "Date" };
      plotlyLayout.yaxis2 = { domain: [0, 0.22] };
    }
  }

  plotlyLayout.annotations = annotations;
  plotlyLayout.legend = HORIZONTAL_LEGEND;
  plotlyLayout.margin = { b: 110 };

  // Mirrors the varying figsize() calls in the CLI's matplotlib version --
  // more panels need more vertical room. The +70 accounts for the
  // horizontal legend row below the chart (see HORIZONTAL_LEGEND) so it
  // doesn't eat into the plotted area itself.
  const heights = {
    "overlay": [500, 650],
    "stacked": [700, 850],
    "side-by-side": [500, 650],
  };
  plotlyLayout.height = heights[layoutMode][showDiff ? 1 : 0] + 70;

  return { axes, plotlyLayout };
}

function renderTable(sections, beforeAfterSections, markDate) {
  if (!statTableEnabled()) {
    tableContainer.innerHTML = "";
    return;
  }

  let html = "";
  for (const { name, records } of beforeAfterSections || []) {
    html += renderBeforeAfter(name, records, markDate);
  }
  for (const { title, records } of sections) {
    html += `<h2>${title}</h2><table><thead><tr>
      <th>Date</th><th>Opponent</th><th>Game</th><th>Season</th><th>Rolling</th>
    </tr></thead><tbody>`;
    for (const r of records) {
      const fmt = (v) => (v === null || v === undefined ? "–" : v.toFixed(3));
      html += `<tr><td>${r.date}</td><td>${r.opponent}</td><td>${fmt(r.game)}</td><td>${fmt(r.cumulative)}</td><td>${fmt(r.rolling)}</td></tr>`;
    }
    html += "</tbody></table>";
  }
  tableContainer.innerHTML = html;
}

// Standings are a single current snapshot across several teams, not a
// per-game time series for one or two "subjects" like everything else
// in this app -- so this gets its own bar-chart renderer and table
// (with its own columns) rather than reusing buildSingleTraces/renderTable.
async function plotStandings(division, season) {
  const url = `/api/standings?division=${encodeURIComponent(division)}&season=${season}`;
  const resp = await fetch(url);
  const payload = await resp.json();
  if (!resp.ok) throw new Error(payload.detail || "Request failed");

  const teams = payload.teams; // already rank-sorted, best team first
  // Plotly's horizontal bars plot the first entry at the bottom, so
  // reverse to put the division leader at the top (mirrors plots.py).
  const ordered = [...teams].reverse();

  const trace = {
    type: "bar",
    orientation: "h",
    x: ordered.map((t) => t.pct),
    y: ordered.map((t) => t.team),
    marker: { color: ordered.map((t) => (t.rank === 1 ? COLOR1 : COLOR2)) },
    text: ordered.map((t) => `${t.wins}-${t.losses}  (${t.pct.toFixed(3)})`),
    textposition: "outside",
    hovertemplate: "%{y}<br>Win%% %{x:.3f}<extra></extra>",
  };

  const maxPct = Math.max(...teams.map((t) => t.pct));

  Plotly.newPlot(chartEl, [trace], {
    title: `${payload.division} Standings (${season} Season)`,
    xaxis: { title: "Win%", range: [0, maxPct * 1.3] },
    margin: { l: 110, r: 90 },
    height: 140 + 60 * teams.length,
    showlegend: false,
  }, { responsive: true });

  renderStandingsTable(payload.division, teams);
}

function renderStandingsTable(divisionName, teams) {
  if (!document.getElementById("showStandingsTable").checked) {
    tableContainer.innerHTML = "";
    return;
  }

  let html = `<h2>${divisionName}</h2><table><thead><tr>
    <th>Rank</th><th>Team</th><th>W</th><th>L</th><th>PCT</th><th>GB</th><th>Streak</th>
  </tr></thead><tbody>`;
  for (const t of teams) {
    html += `<tr><td>${t.rank}</td><td>${t.team}</td><td>${t.wins}</td><td>${t.losses}</td>`
          + `<td>${t.pct.toFixed(3)}</td><td>${t.games_back}</td><td>${t.streak}</td></tr>`;
  }
  html += "</tbody></table>";
  tableContainer.innerHTML = html;
}

// Dashed vertical marker at a date of interest, as Plotly layout shapes.
// One shape per x-axis so every panel of a multi-panel layout gets it.
// xValue is a date string on date axes, or a numeric position on the
// velo chart's categorical game axis.
function markDateShapes(xValue, xAxisRefs) {
  return (xAxisRefs || ["x"]).map((ref) => ({
    type: "line", xref: ref, yref: "paper",
    x0: xValue, x1: xValue, y0: 0, y1: 1,
    line: { color: "black", width: 1.5, dash: "dot" }, opacity: 0.7,
  }));
}

function markDateAnnotation(xValue, label) {
  return {
    x: xValue, y: 1, xref: "x", yref: "paper", text: label,
    showarrow: false, xanchor: "left", yanchor: "bottom",
    font: { size: 10, color: "black" }, opacity: 0.7,
  };
}

// Where a date sits on the velo chart's integer game axis: the gap
// before the first game on or after it (mirrors the CLI).
function markPositionOnIndexAxis(dates, markDate) {
  const i = dates.findIndex((d) => d >= markDate);
  return (i === -1 ? dates.length : i) - 0.5;
}

// Before/after summary of the per-game values, matching the CLI's
// format_before_after_table: the marked date counts as "after", means
// are of per-game values (never the rolling line), and games where the
// stat is undefined are excluded from both count and mean.
function beforeAfterSummary(records, markDate) {
  const side = (keep) => {
    const values = records
      .filter((r) => (r.date >= markDate) === keep)
      .map((r) => r.game)
      .filter((v) => v !== null && v !== undefined && !Number.isNaN(v));
    const mean = values.length
      ? values.reduce((a, b) => a + b, 0) / values.length : null;
    return { games: values.length, mean };
  };
  const before = side(false);
  const after = side(true);
  const change = (before.mean === null || after.mean === null)
    ? null : after.mean - before.mean;
  return { before, after, change };
}

function renderBeforeAfter(name, records, markDate) {
  const { before, after, change } = beforeAfterSummary(records, markDate);
  const fmt = (v) => (v === null ? "–" : v.toFixed(3));
  return `<h2>${name} — before/after ${markDate}</h2><table><thead><tr>
    <th>Period</th><th>Games</th><th>Mean</th><th>Change</th>
  </tr></thead><tbody>
    <tr><td>before</td><td>${before.games}</td><td>${fmt(before.mean)}</td><td></td></tr>
    <tr><td>after</td><td>${after.games}</td><td>${fmt(after.mean)}</td>
        <td>${change === null ? "" : (change >= 0 ? "+" : "") + change.toFixed(3)}</td></tr>
  </tbody></table>`;
}

// Optional &start=/&end= fragment, shared by the stat endpoints.
function dateRangeQuery(start, end) {
  return (start ? `&start=${start}` : "") + (end ? `&end=${end}` : "");
}

async function plotSingle(player, stat, season, window, showCumulative, start, end, markDate) {
  const url = `/api/player?name=${encodeURIComponent(player)}&stat=${stat}&season=${season}&window=${window}`
            + dateRangeQuery(start, end);
  const resp = await fetch(url);
  const payload = await resp.json();
  if (!resp.ok) throw new Error(payload.detail || "Request failed");

  const traces = buildSingleTraces(payload.data, payload.label, showCumulative, window);
  const layout = {
    title: `${payload.name} — ${payload.label} Over Time `
         + `(${season} Season, ${window}-game rolling)`,
    yaxis: { title: payload.label },
    xaxis: { title: "Date" },
    legend: HORIZONTAL_LEGEND,
    margin: { b: 110 },
  };
  if (markDate) {
    layout.shapes = markDateShapes(markDate);
    layout.annotations = [markDateAnnotation(markDate, markDate)];
  }
  Plotly.newPlot(chartEl, traces, layout, { responsive: true });

  renderTable([{ title: payload.name, records: payload.data }],
              markDate ? [{ name: payload.name, records: payload.data }] : null, markDate);
}

async function plotCompare(player1, player2, stat, season, window, showCumulative, layoutMode, showDiff, start, end, markDate) {
  const url = `/api/compare?player1=${encodeURIComponent(player1)}&player2=${encodeURIComponent(player2)}&stat=${stat}&season=${season}&window=${window}`
            + dateRangeQuery(start, end);
  const resp = await fetch(url);
  const payload = await resp.json();
  if (!resp.ok) throw new Error(payload.detail || "Request failed");

  const name1 = payload.player1.name;
  const name2 = payload.player2.name;
  const { axes, plotlyLayout } = computeComparisonLayout(layoutMode, showDiff, name1, name2);

  const traces = [
    ...buildComparisonTraces(payload.player1.data, name1, COLOR1, showCumulative, axes.p1),
    ...buildComparisonTraces(payload.player2.data, name2, COLOR2, showCumulative, axes.p2),
  ];

  const label = payload.label;
  plotlyLayout.yaxis.title = label;
  if (plotlyLayout.yaxis2 && layoutMode !== "overlay") plotlyLayout.yaxis2.title = label;

  if (showDiff) {
    const { dates, diff } = computeDiff(payload.player1.data, payload.player2.data);
    traces.push(...buildDiffTraces(dates, diff, COLOR1, COLOR2, axes.diff));
    const diffTitle = `Per-game ${label} diff<br>(${name1} − ${name2})`;
    plotlyLayout.yaxis3 ? (plotlyLayout.yaxis3.title = diffTitle)
                        : (plotlyLayout.yaxis2.title = diffTitle);
    plotlyLayout.shapes = [{
      type: "line", xref: "paper", x0: 0, x1: 1,
      yref: axes.diff.yaxis, y0: 0, y1: 0,
      line: { color: "gray", width: 1 },
    }];
  }

  plotlyLayout.title = layoutMode === "overlay"
    ? `${name1} vs ${name2} — ${label} (${season} Season, ${window}-game rolling)`
    : `${label} (${season} Season, ${window}-game rolling)`;

  if (markDate) {
    // One shape per panel's x-axis; overlay reuses "x" for both.
    const refs = [...new Set(Object.values(axes).map((a) => a.xaxis))];
    plotlyLayout.shapes = (plotlyLayout.shapes || []).concat(markDateShapes(markDate, refs));
  }

  Plotly.newPlot(chartEl, traces, plotlyLayout, { responsive: true });

  renderTable(
    [{ title: name1, records: payload.player1.data },
     { title: name2, records: payload.player2.data }],
    markDate ? [{ name: name1, records: payload.player1.data },
                { name: name2, records: payload.player2.data }] : null,
    markDate);
}

// One column of jittered dots per game, colored by pitch type, plus a
// dashed line tracing each game's max velo (mirrors the CLI's
// plot_pitch_velocities). Games sit at integer x positions labeled with
// their dates -- a categorical axis can't take the +/- jitter offsets.
// Plotly's default categorical palette (matches matplotlib's tab10), so a
// pitch type keeps one color across its dots and its box across draws.
const VELO_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                      "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];

async function plotVelo(player, season, start, end, box, markDate) {
  let url = `/api/pitch-velocities?name=${encodeURIComponent(player)}&season=${season}`;
  if (start) url += `&start=${start}`;
  if (end) url += `&end=${end}`;
  const resp = await fetch(url);
  const payload = await resp.json();
  if (!resp.ok) throw new Error(payload.detail || "Request failed");

  const pitches = payload.pitches;
  const dates = [...new Set(pitches.map((p) => p.date))].sort();
  const xByDate = new Map(dates.map((d, i) => [d, i]));
  const types = [...new Set(pitches.map((p) => p.pitch_type))].sort();
  const colorByType = new Map(types.map((t, i) => [t, VELO_PALETTE[i % VELO_PALETTE.length]]));

  // Dots recede to background context when boxes carry the summary.
  const dotOpacity = box ? 0.2 : 0.6;

  const traces = types.map((type) => {
    const ofType = pitches.filter((p) => p.pitch_type === type);
    return {
      x: ofType.map((p) => xByDate.get(p.date) + (Math.random() * 0.56 - 0.28)),
      y: ofType.map((p) => p.velo),
      name: type,
      type: "scatter",
      mode: "markers",
      marker: { size: 5, color: colorByType.get(type), opacity: dotOpacity },
      text: ofType.map((p) => p.date),
      hovertemplate: "%{text}<br>%{y:.1f} mph<extra>" + type + "</extra>",
    };
  });

  // Box-and-whisker overlay (mirrors the CLI's plot_pitch_velocities box
  // arg): "game" is one box per game over all pitches; "type" is one box
  // per pitch type per game, offset side by side via boxmode "group".
  if (box === "game") {
    traces.push({
      type: "box", x: pitches.map((p) => xByDate.get(p.date)), y: pitches.map((p) => p.velo),
      name: "All pitches", line: { color: "#6b7280" }, fillcolor: "rgba(154,161,172,0.35)",
      boxpoints: false, showlegend: false, hoverinfo: "y",
    });
  } else if (box === "type") {
    for (const type of types) {
      const ofType = pitches.filter((p) => p.pitch_type === type);
      traces.push({
        type: "box", x: ofType.map((p) => xByDate.get(p.date)), y: ofType.map((p) => p.velo),
        name: type, line: { color: colorByType.get(type) }, fillcolor: colorByType.get(type),
        opacity: 0.5, boxpoints: false, showlegend: false,
        hovertemplate: "%{y:.1f} mph<extra>" + type + "</extra>",
      });
    }
  }

  const gameMax = dates.map((d) =>
    Math.max(...pitches.filter((p) => p.date === d).map((p) => p.velo)));
  traces.push({
    x: dates.map((d, i) => i),
    y: gameMax,
    name: "Game max",
    type: "scatter",
    mode: "lines+markers",
    line: { color: "black", width: 1, dash: "dash" },
    marker: { symbol: "line-ew-open", size: 12 },
    hovertemplate: "%{y:.1f} mph<extra>Game max</extra>",
  });

  const veloLayout = {
    title: `${payload.name} — Pitch Velocities by Game (${season} Season)`,
    // type linear (not auto): box traces would otherwise flip the axis to
    // categorical and break the dots' fractional jitter positions.
    // zeroline off: the x=0 zeroline would draw a bar through game 1's column.
    xaxis: { type: "linear", title: "Game date", tickvals: dates.map((d, i) => i),
             ticktext: dates, tickangle: 45, zeroline: false },
    yaxis: { title: "Velocity (mph)" },
    boxmode: "group",
    // Pushed lower than the shared legend position so it clears the
    // angled date labels plus the axis title.
    legend: { ...HORIZONTAL_LEGEND, y: -0.28 },
    margin: { b: 130 },
    height: 570,
  };
  if (markDate) {
    const pos = markPositionOnIndexAxis(dates, markDate);
    veloLayout.shapes = markDateShapes(pos);
    veloLayout.annotations = [markDateAnnotation(pos, markDate)];
  }
  Plotly.newPlot(chartEl, traces, veloLayout, { responsive: true });

  renderVeloTable(payload.name, pitches, dates);
}

function renderVeloTable(playerName, pitches, dates) {
  if (!document.getElementById("showVeloTable").checked) {
    tableContainer.innerHTML = "";
    return;
  }

  const median = (values) => {
    const sorted = [...values].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  };

  let html = `<h2>${playerName}</h2><table><thead><tr>
    <th>Date</th><th>Opponent</th><th>Pitches</th><th>Max</th><th>Median</th><th>Min</th>
  </tr></thead><tbody>`;
  for (const date of dates) {
    const game = pitches.filter((p) => p.date === date);
    const velos = game.map((p) => p.velo);
    html += `<tr><td>${date}</td><td>${game[0].opponent}</td><td>${velos.length}</td>`
          + `<td>${Math.max(...velos).toFixed(1)}</td><td>${median(velos).toFixed(1)}</td>`
          + `<td>${Math.min(...velos).toFixed(1)}</td></tr>`;
  }
  html += "</tbody></table>";
  tableContainer.innerHTML = html;
}

// Two pitchers' per-game average velocity for one pitch type, each drawn
// as a marked mean line over a shaded min-max band (mirrors the CLI's
// plot_pitch_velocity_comparison). Real date x-axis, arranged stacked /
// side-by-side / overlay.
async function plotVeloCompare(player1, player2, season, start, end, pitchType, layoutMode, box, markDate) {
  let url = `/api/pitch-velocities-compare?player1=${encodeURIComponent(player1)}`
          + `&player2=${encodeURIComponent(player2)}&season=${season}`
          + `&pitch_type=${encodeURIComponent(pitchType)}`;
  if (start) url += `&start=${start}`;
  if (end) url += `&end=${end}`;
  const resp = await fetch(url);
  const payload = await resp.json();
  if (!resp.ok) throw new Error(payload.detail || "Request failed");

  const p1 = payload.player1;
  const p2 = payload.player2;
  const { axes, plotlyLayout } = computeVeloLayout(layoutMode, p1.name, p2.name);
  if (box) plotlyLayout.boxmode = "overlay";

  const traces = [
    ...buildVeloBandTraces(p1, COLOR1, axes.p1, layoutMode === "overlay", box),
    ...buildVeloBandTraces(p2, COLOR2, axes.p2, layoutMode === "overlay", box),
  ];

  plotlyLayout.title = layoutMode === "overlay"
    ? `${p1.name} vs ${p2.name} — ${payload.pitch_type} Velocity (${season} Season)`
    : `${payload.pitch_type} Velocity by Game (${season} Season)`;

  if (markDate) {
    const refs = [...new Set(Object.values(axes).map((a) => a.xaxis))];
    plotlyLayout.shapes = (plotlyLayout.shapes || []).concat(markDateShapes(markDate, refs));
  }

  Plotly.newPlot(chartEl, traces, plotlyLayout, { responsive: true });
  renderVeloComparisonTable([p1, p2], payload.pitch_type);
}

// min + max as two zero-width lines with the max filling down to the min
// (the shaded band), then the mean as a marked line on top. `fill:
// "tonexty"` fills to the immediately preceding trace, so min must sit
// right before max in the array.
function buildVeloBandTraces(player, color, axisIds, showLegend, box) {
  const g = player.games;
  const dates = g.map((r) => r.date);
  const common = { x: dates, xaxis: axisIds.xaxis, yaxis: axisIds.yaxis };
  // Track the median with boxes (the box's own centre line) and the mean
  // with the band.
  const centerLabel = box ? "median" : "avg";
  const centerLine = {
    ...common, y: g.map((r) => (box ? r.median : r.mean)), mode: "lines+markers", type: "scatter",
    line: { color, width: 2 }, marker: { size: 5, color },
    name: player.name, showlegend: showLegend,
    text: g.map((r) => r.opponent),
    hovertemplate: "%{x}<br>%{text}<br>" + centerLabel + " %{y:.1f} mph<extra>" + player.name + "</extra>",
  };
  // box: a box-and-whisker per game from precomputed stats (quartiles +
  // full min/max whiskers) in place of the min-max band.
  if (box) {
    return [
      { ...common, type: "box",
        q1: g.map((r) => r.q1), median: g.map((r) => r.median), q3: g.map((r) => r.q3),
        lowerfence: g.map((r) => r.min), upperfence: g.map((r) => r.max),
        line: { color }, fillcolor: withAlpha(color, 0.25),
        showlegend: false, hoverinfo: "skip" },
      centerLine,
    ];
  }
  return [
    { ...common, y: g.map((r) => r.min), mode: "lines", type: "scatter", line: { width: 0 },
      hoverinfo: "skip", showlegend: false },
    { ...common, y: g.map((r) => r.max), mode: "lines", type: "scatter", line: { width: 0 },
      fill: "tonexty", fillcolor: withAlpha(color, 0.15), hoverinfo: "skip", showlegend: false },
    centerLine,
  ];
}

// Axis ids + domains for the three velo-comparison arrangements. Stacked
// shares the date axis (top labels hidden) and side-by-side shares the
// velocity axis, so each layout makes its intended comparison direct.
function computeVeloLayout(layoutMode, name1, name2) {
  const plotlyLayout = { margin: { b: 80 }, height: layoutMode === "stacked" ? 660 : 520 };
  const annotations = [];
  const annotate = (text, x, y) => annotations.push({
    text, x, y, xref: "paper", yref: "paper", showarrow: false,
    xanchor: "center", yanchor: "bottom", font: { size: 13 },
  });
  let axes;

  // type "date" is set explicitly (not left to inference): box traces
  // would otherwise flip the axis to categorical and break alignment
  // with the scatter mean line.
  if (layoutMode === "overlay") {
    axes = { p1: { xaxis: "x", yaxis: "y" }, p2: { xaxis: "x", yaxis: "y" } };
    plotlyLayout.xaxis = { type: "date", title: "Game date" };
    plotlyLayout.yaxis = { title: "Velocity (mph)" };
    plotlyLayout.legend = { ...HORIZONTAL_LEGEND };
  } else if (layoutMode === "side-by-side") {
    axes = { p1: { xaxis: "x", yaxis: "y" }, p2: { xaxis: "x2", yaxis: "y2" } };
    const gap = 0.08;
    const half = (1 - gap) / 2;
    plotlyLayout.xaxis = { type: "date", domain: [0, half], anchor: "y", title: "Game date" };
    plotlyLayout.yaxis = { title: "Velocity (mph)" };
    plotlyLayout.xaxis2 = { type: "date", domain: [half + gap, 1], anchor: "y2", title: "Game date" };
    plotlyLayout.yaxis2 = { matches: "y" };
    annotate(name1, half / 2, 1.02);
    annotate(name2, half + gap + half / 2, 1.02);
    plotlyLayout.showlegend = false;
  } else {  // stacked
    axes = { p1: { xaxis: "x", yaxis: "y" }, p2: { xaxis: "x2", yaxis: "y2" } };
    plotlyLayout.yaxis = { domain: [0.56, 1], title: "Velocity (mph)" };
    plotlyLayout.yaxis2 = { domain: [0, 0.44], title: "Velocity (mph)", matches: "y" };
    plotlyLayout.xaxis = { type: "date", anchor: "y", matches: "x2", showticklabels: false };
    plotlyLayout.xaxis2 = { type: "date", anchor: "y2", title: "Game date" };
    annotate(name1, 0.5, 1.0);
    annotate(name2, 0.5, 0.46);
    plotlyLayout.showlegend = false;
  }

  plotlyLayout.annotations = annotations;
  return { axes, plotlyLayout };
}

function renderVeloComparisonTable(players, pitchType) {
  if (!document.getElementById("showVeloTable").checked) {
    tableContainer.innerHTML = "";
    return;
  }

  let html = "";
  for (const { name, games } of players) {
    html += `<h2>${name} — ${pitchType}</h2><table><thead><tr>
      <th>Date</th><th>Opponent</th><th>Pitches</th><th>Avg</th><th>Min</th><th>Max</th>
    </tr></thead><tbody>`;
    for (const g of games) {
      html += `<tr><td>${g.date}</td><td>${g.opponent}</td><td>${g.count}</td>`
            + `<td>${g.mean.toFixed(1)}</td><td>${g.min.toFixed(1)}</td><td>${g.max.toFixed(1)}</td></tr>`;
    }
    html += "</tbody></table>";
  }
  tableContainer.innerHTML = html;
}

// Mode toggle: swaps which field group is visible and which plotting
// path the submit handler takes.
const modeButtons = document.querySelectorAll(".mode-btn");
const statFields = document.getElementById("statFields");
const standingsFields = document.getElementById("standingsFields");
const veloFields = document.getElementById("veloFields");
const divisionFields = document.getElementById("divisionFields");
const teamWinFields = document.getElementById("teamWinFields");
const standingsViewSelect = document.getElementById("standingsView");
const player1Input = document.getElementById("player1");
const veloPlayerInput = document.getElementById("veloPlayer");
const team1Input = document.getElementById("team1");

// Pitching and Batting share one set of fields; only the stat dropdown
// differs between them.
const STAT_MODES = ["pitching", "batting"];

function activeMode() {
  return document.querySelector(".mode-btn.active").dataset.mode;
}

function standingsView() {
  return standingsViewSelect.value;
}

// Comparison options do nothing until a second name is entered, so grey
// them out (rather than hide) while they're inert -- they stay
// discoverable, and disabling stops keyboard focus landing on a control
// that can't affect the chart.
function syncCompareOptions() {
  for (const field of document.querySelectorAll(".compare-only[data-compare-for]")) {
    const partner = document.getElementById(field.dataset.compareFor);
    const active = partner.value.trim().length > 0;
    field.classList.toggle("inactive", !active);
    for (const control of field.querySelectorAll("select, input")) {
      control.disabled = !active;
    }
  }
}

function setMode(mode) {
  modeButtons.forEach((btn) => btn.classList.toggle("active", btn.dataset.mode === mode));
  const isStatMode = STAT_MODES.includes(mode);
  statFields.hidden = !isStatMode;
  standingsFields.hidden = mode !== "standings";
  veloFields.hidden = mode !== "velo";
  if (isStatMode) populateStatSelect(mode);
  setStandingsView(standingsView());
  // A field's "required" doesn't reliably get exempted from constraint
  // validation just because an ancestor is hidden (browser-dependent),
  // so toggle it directly rather than relying on that.
  player1Input.required = isStatMode;
  veloPlayerInput.required = mode === "velo";
  syncCompareOptions();
}

function setStandingsView(view) {
  const inStandings = activeMode() === "standings";
  divisionFields.hidden = view !== "division";
  teamWinFields.hidden = view !== "win_pct";
  team1Input.required = inStandings && view === "win_pct";
}

modeButtons.forEach((btn) => btn.addEventListener("click", () => setMode(btn.dataset.mode)));
standingsViewSelect.addEventListener("change", () => setStandingsView(standingsView()));
for (const id of ["player2", "team2"]) {
  document.getElementById(id).addEventListener("input", syncCompareOptions);
}

document.getElementById("controls").addEventListener("submit", async (event) => {
  event.preventDefault();
  showError("");

  const mode = document.querySelector(".mode-btn.active").dataset.mode;

  try {
    if (mode === "standings" && standingsView() === "division") {
      const division = document.getElementById("division").value;
      const season = document.getElementById("standingsSeason").value;
      await plotStandings(division, season);
    } else if (mode === "standings") {
      // Team win% over time: same chart machinery as a player stat, just
      // keyed on team names and with the stat fixed (it's the only one).
      const team1 = document.getElementById("team1").value.trim();
      const team2 = document.getElementById("team2").value.trim();
      const season = document.getElementById("teamSeason").value;
      const window = document.getElementById("teamWindow").value;
      const showCumulative = document.getElementById("teamShowCumulative").checked;
      const start = document.getElementById("teamStart").value;
      const end = document.getElementById("teamEnd").value;
      const mark = document.getElementById("teamMark").value;
      if (team2) {
        await plotCompare(team1, team2, "win_pct", season, window, showCumulative,
                          document.getElementById("teamLayout").value,
                          document.getElementById("teamShowDiff").checked,
                          start, end, mark);
      } else {
        await plotSingle(team1, "win_pct", season, window, showCumulative, start, end, mark);
      }
    } else if (mode === "velo") {
      const player = document.getElementById("veloPlayer").value.trim();
      const player2 = document.getElementById("veloPlayer2").value.trim();
      const season = document.getElementById("veloSeason").value;
      const start = document.getElementById("veloStart").value;
      const end = document.getElementById("veloEnd").value;
      const box = document.getElementById("veloBox").value;
      const veloMark = document.getElementById("veloMark").value;
      if (player2) {
        const pitchType = document.getElementById("veloPitchType").value.trim() || "Four-Seam Fastball";
        const layoutMode = document.getElementById("veloLayout").value;
        // In comparison any box selection means per-game boxes (one pitch
        // type already), so "type" and "game" both just turn boxes on.
        await plotVeloCompare(player, player2, season, start, end, pitchType, layoutMode,
                              Boolean(box), veloMark);
      } else {
        await plotVelo(player, season, start, end, box, veloMark);
      }
    } else {
      const player1 = document.getElementById("player1").value.trim();
      const player2 = document.getElementById("player2").value.trim();
      const stat = statSelect.value;
      const season = document.getElementById("season").value;
      const window = document.getElementById("window").value;
      const showCumulative = document.getElementById("showCumulative").checked;
      const layoutMode = document.getElementById("layout").value;
      const showDiff = document.getElementById("showDiff").checked;
      const statStart = document.getElementById("statStart").value;
      const statEnd = document.getElementById("statEnd").value;
      const statMark = document.getElementById("statMark").value;

      if (player2) {
        await plotCompare(player1, player2, stat, season, window, showCumulative,
                          layoutMode, showDiff, statStart, statEnd, statMark);
      } else {
        await plotSingle(player1, stat, season, window, showCumulative,
                         statStart, statEnd, statMark);
      }
    }
  } catch (err) {
    showError(err.message);
    Plotly.purge(chartEl);
    // purge empties the div but leaves the js-plotly-plot class behind,
    // which would keep the chart card visible as an empty white box
    chartEl.className = "";
    tableContainer.innerHTML = "";
  }
});

function debounce(fn, delayMs) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delayMs);
  };
}

// Populates a <datalist> from /api/search-players as the user types, so
// the input field's native autocomplete dropdown suggests real player
// names instead of the user having to guess exact spelling and find out
// via a 404 on submit. Matches the server-side minimum length in web.py.
const MIN_SEARCH_LENGTH = 2;

async function updatePlayerSuggestions(inputId, datalistId) {
  const query = document.getElementById(inputId).value.trim();
  const datalist = document.getElementById(datalistId);

  if (query.length < MIN_SEARCH_LENGTH) {
    datalist.replaceChildren();
    return;
  }

  const resp = await fetch(`/api/search-players?q=${encodeURIComponent(query)}`);
  if (!resp.ok) return;
  const players = await resp.json();

  datalist.replaceChildren(...players.map((p) => {
    const option = document.createElement("option");
    option.value = p.name;
    return option;
  }));
}

function wireAutocomplete(inputId, datalistId) {
  const debounced = debounce(() => updatePlayerSuggestions(inputId, datalistId), 250);
  document.getElementById(inputId).addEventListener("input", debounced);
}

wireAutocomplete("player1", "player1-suggestions");
wireAutocomplete("player2", "player2-suggestions");
wireAutocomplete("veloPlayer", "veloPlayer-suggestions");
wireAutocomplete("veloPlayer2", "veloPlayer2-suggestions");

// Default the season inputs to the current year (the backend also falls
// back to the current season server-side when the param is omitted).
document.getElementById("season").value = new Date().getFullYear();
document.getElementById("standingsSeason").value = new Date().getFullYear();
document.getElementById("teamSeason").value = new Date().getFullYear();
document.getElementById("veloSeason").value = new Date().getFullYear();

setStandingsView(standingsView());
syncCompareOptions();
loadStats();
