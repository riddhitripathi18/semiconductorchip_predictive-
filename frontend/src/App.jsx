import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Cpu,
  GitBranch,
  Info,
  Layers,
  ListOrdered,
  Moon,
  Search,
  Sparkles,
  Sun,
  Target,
} from "lucide-react";

const METHOD_META = {
  default_order: { label: "default_order", color: "#94a3b8" },
  random_expected: { label: "random_expected", color: "#64748b" },
  recent_fail_first: { label: "recent_fail_first", color: "#f59e0b" },
  changed_region_cov: { label: "changed_region_cov", color: "#10b981" },
  lgbm_ranker: { label: "lgbm_ranker", color: "#3b82f6" },
};

function parseCi(ciStr) {
  const m = String(ciStr || "").match(/\[([\d.]+),\s*([\d.]+)\]/);
  return m ? [Number(m[1]), Number(m[2])] : [0, 0];
}

function ConfidenceChart({ rows }) {
  const maxVal = Math.max(
    ...rows.map((r) => {
      const [, hi] = parseCi(r.runs_ci95);
      return Math.max(r.runs_mean, hi);
    }),
    5
  );
  const w = 680;
  const rowH = 38;
  const leftPad = 155;
  const rightPad = 70;
  const plotW = w - leftPad - rightPad;
  const h = rows.length * rowH + 34;

  const toX = (val) => leftPad + (val / maxVal) * plotW;

  return (
    <div className="chart-box">
      <div className="muted" style={{ marginBottom: 8 }}>
        Mean Runs to First Failure with <strong>95% Bootstrap Confidence Intervals</strong> (lower is faster)
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", minWidth: 520, height: "auto", display: "block" }}>
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const val = maxVal * frac;
          const x = toX(val);
          return (
            <g key={frac}>
              <line x1={x} y1={8} x2={x} y2={h - 24} stroke="var(--border)" strokeDasharray="3 3" />
              <text x={x} y={h - 6} textAnchor="middle" fontSize="11" fill="var(--muted)">
                {val.toFixed(0)}
              </text>
            </g>
          );
        })}

        {rows.map((r, i) => {
          const [lo, hi] = parseCi(r.runs_ci95);
          const y = 20 + i * rowH;
          const color = METHOD_META[r.method]?.color || "#3b82f6";
          const xMean = toX(r.runs_mean);
          const xLo = toX(lo);
          const xHi = toX(hi);
          return (
            <g key={r.method}>
              <text x={leftPad - 10} y={y + 4} textAnchor="end" fontSize="12" fontWeight="600" fill="var(--fg)" fontFamily="monospace">
                {r.method}
              </text>
              <line x1={leftPad} y1={y} x2={w - rightPad} y2={y} stroke="var(--track)" strokeWidth="2" />
              {/* 95% CI whisker */}
              <line x1={xLo} y1={y} x2={xHi} y2={y} stroke={color} strokeWidth="4" strokeLinecap="round" opacity="0.45" />
              <line x1={xLo} y1={y - 6} x2={xLo} y2={y + 6} stroke={color} strokeWidth="2" />
              <line x1={xHi} y1={y - 6} x2={xHi} y2={y + 6} stroke={color} strokeWidth="2" />
              {/* Mean dot */}
              <circle cx={xMean} cy={y} r="6.5" fill={color} stroke="var(--surface)" strokeWidth="2" />
              <text x={w - rightPad + 10} y={y + 4} fontSize="12" fontWeight="700" fill="var(--fg)" fontFamily="monospace">
                {r.runs_mean.toFixed(2)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function OverviewTab({ data }) {
  const [slice, setSlice] = useState("all");
  const [clustSet, setClustSet] = useState("all");

  const rankingRows = useMemo(
    () => data.ranking_comparison.filter((r) => r.subset === slice),
    [data.ranking_comparison, slice]
  );

  const clustRows = clustSet === "all" ? data.clustering_all : data.clustering_unambiguous;

  return (
    <div>
      <div className="hero-kpis">
        <div className="hero-kpi" style={{ "--accent": "var(--green)" }}>
          <div className="hero-kpi-top">
            <span>Best Focused Catch</span>
            <Target size={15} />
          </div>
          <div className="hero-kpi-val">3.09 runs</div>
          <div className="hero-kpi-sub">Coverage heuristic vs. 26.36 default (88% fewer runs)</div>
        </div>

        <div className="hero-kpi" style={{ "--accent": "var(--primary)" }}>
          <div className="hero-kpi-top">
            <span>LightGBM Ranker</span>
            <Sparkles size={15} />
          </div>
          <div className="hero-kpi-val">2.81 runs</div>
          <div className="hero-kpi-sub">All failing commits (3.64 focused; beats recent-fail 8.62)</div>
        </div>

        <div className="hero-kpi" style={{ "--accent": "var(--indigo)" }}>
          <div className="hero-kpi-top">
            <span>Multi-Bug Clustering</span>
            <Layers size={15} />
          </div>
          <div className="hero-kpi-val">0.709 ARI</div>
          <div className="hero-kpi-sub">Unambiguous 2-cause commits (+0.127 over signature baseline)</div>
        </div>

        <div className="hero-kpi" style={{ "--accent": "var(--amber)" }}>
          <div className="hero-kpi-top">
            <span>Bonus RTL Localization</span>
            <Cpu size={15} />
          </div>
          <div className="hero-kpi-val">90.9% Top-3</div>
          <div className="hero-kpi-sub">Focused bugs across 7 PicoRV32 regions (42.9% chance)</div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h2>
            <BarChart3 size={18} />
            Test Prioritization Benchmark (Held-Out Split)
          </h2>
          <div className="seg-group">
            {[
              ["all", "All (n=16)"],
              ["focused", "Focused 1-15 fails (n=11)"],
              ["broad", "Broad >15 fails (n=5)"],
            ].map(([key, label]) => (
              <button
                key={key}
                className={`seg-btn ${slice === key ? "active" : ""}`}
                onClick={() => setSlice(key)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <ConfidenceChart rows={rankingRows} />

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Method</th>
                <th>Runs to 1st Fail</th>
                <th>95% CI</th>
                <th>TTFF (s)</th>
                <th>Recall @ 10%</th>
                <th>Recall @ 20%</th>
              </tr>
            </thead>
            <tbody>
              {rankingRows.map((r) => {
                const isBest = r.method === "changed_region_cov";
                const isMl = r.method === "lgbm_ranker";
                return (
                  <tr key={r.method}>
                    <td className="mono">
                      {r.method}{" "}
                      {isBest && <span className="badge badge-pass">BEST</span>}
                      {isMl && <span className="badge badge-info">ML</span>}
                    </td>
                    <td>
                      <strong>{r.runs_mean.toFixed(2)}</strong>
                    </td>
                    <td className="mono">{r.runs_ci95}</td>
                    <td className="mono">{r.ttff_s_mean.toFixed(4)}s</td>
                    <td>{(r.recall10_mean * 100).toFixed(1)}%</td>
                    <td>{(r.recall20_mean * 100).toFixed(1)}%</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="callout">
          <Info size={18} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>
            <strong>Honest evaluation:</strong> Both <code>changed_region_cov</code> (2.50 runs all / 3.09 focused)
            and <code>lgbm_ranker</code> (2.81 runs all / 3.64 focused) dramatically outperform{" "}
            <code>recent_fail_first</code> (8.62) and <code>default_order</code> (18.44). Because their 95%
            bootstrap confidence intervals overlap, deterministic line-coverage overlap is doing most of the heavy
            lifting here.
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h2>
              <Layers size={18} />
              Multi-Bug Failure Clustering
            </h2>
            <div className="seg-group">
              {[
                ["all", "All (n=25)"],
                ["unambiguous", "2-Cause (n=11)"],
              ].map(([key, label]) => (
                <button
                  key={key}
                  className={`seg-btn ${clustSet === key ? "active" : ""}`}
                  onClick={() => setClustSet(key)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Method</th>
                  <th>Mean ARI</th>
                  <th>95% CI</th>
                  <th>Mean NMI</th>
                </tr>
              </thead>
              <tbody>
                {clustRows.map((r) => (
                  <tr key={r.method}>
                    <td className="mono">{r.method}</td>
                    <td>
                      <strong>{r.ari_mean.toFixed(3)}</strong>
                    </td>
                    <td className="mono">{r.ari_ci95}</td>
                    <td>{r.nmi_mean.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h2>
              <Cpu size={18} />
              Bonus: Ochiai RTL Bug Localization
            </h2>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Slice</th>
                  <th>Commits</th>
                  <th>Top-1 Hit</th>
                  <th>Top-3 Hit</th>
                </tr>
              </thead>
              <tbody>
                {data.localization_summary.map((r) => (
                  <tr key={r.slice}>
                    <td>
                      <strong>{r.slice}</strong>
                    </td>
                    <td>{r.commits}</td>
                    <td>{(r.top1_accuracy * 100).toFixed(1)}%</td>
                    <td>
                      <strong>{(r.top3_accuracy * 100).toFixed(1)}%</strong>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="callout">
            <CheckCircle2 size={17} style={{ flexShrink: 0, marginTop: 1 }} />
            <div>Random baseline across 7 active PicoRV32 regions: Top-1 = 14.3%, Top-3 = 42.9%.</div>
          </div>
        </div>
      </div>
    </div>
  );
}

function CommitExplorerTab({ data }) {
  const [bucketFilter, setBucketFilter] = useState("all");
  const filteredCommits = useMemo(() => {
    if (bucketFilter === "all") return data.commits;
    return data.commits.filter((c) => c.bucket === bucketFilter);
  }, [data.commits, bucketFilter]);

  const [selectedId, setSelectedId] = useState(data.commits[0]?.change_id || "");
  const [filterFail, setFilterFail] = useState("all");
  const [query, setQuery] = useState("");

  const commit = useMemo(
    () => filteredCommits.find((c) => c.change_id === selectedId) || filteredCommits[0],
    [filteredCommits, selectedId]
  );

  const visibleTests = useMemo(() => {
    if (!commit) return [];
    return commit.tests.filter((t) => {
      if (filterFail === "fail" && t.failed !== 1) return false;
      if (query && !t.test_id.toLowerCase().includes(query.toLowerCase())) return false;
      return true;
    });
  }, [commit, filterFail, query]);

  if (!commit) return null;

  const maxScore = Math.max(...commit.tests.map((t) => Math.abs(t.lgbm_score)), 1);

  return (
    <div>
      <div className="card">
        <div className="card-header">
          <h2>
            <Activity size={18} />
            Commit Diff &amp; First-Failure Speedup
          </h2>
          <div className="controls">
            <div className="seg-group">
              {[
                ["all", "All"],
                ["focused", "Focused"],
                ["broad", "Broad"],
              ].map(([k, lbl]) => (
                <button
                  key={k}
                  className={`seg-btn ${bucketFilter === k ? "active" : ""}`}
                  onClick={() => setBucketFilter(k)}
                >
                  {lbl}
                </button>
              ))}
            </div>
            <select value={commit.change_id} onChange={(e) => setSelectedId(e.target.value)}>
              {filteredCommits.map((c) => (
                <option key={c.change_id} value={c.change_id}>
                  {c.change_id} — {c.region} ({c.bucket}, {c.num_failed} fails)
                </option>
              ))}
            </select>
            <span className={`badge ${commit.bucket === "focused" ? "badge-info" : "badge-warn"}`}>
              {commit.bucket.toUpperCase()} ({commit.num_failed}/49 failed)
            </span>
          </div>
        </div>

        <div className="diff-box">
          <div className="diff-head">
            <span>
              rtl/picorv32/picorv32.v : Line {commit.line_no} ({commit.region})
            </span>
            <span>mutation: {commit.op_type}</span>
          </div>
          <div className="diff-line diff-del">- {commit.before}</div>
          <div className="diff-line diff-add">+ {commit.after}</div>
        </div>

        <div className="kpi-grid">
          <div className="kpi">
            <div className="kpi-label">Default Suite Order</div>
            <div className="kpi-val">Run #{commit.first_fail_ranks.default_order}</div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Recent-Fail Baseline</div>
            <div className="kpi-val" style={{ color: "var(--amber)" }}>
              Run #{commit.first_fail_ranks.recent_fail_first}
            </div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Coverage Heuristic</div>
            <div className="kpi-val" style={{ color: "var(--green)" }}>
              Run #{commit.first_fail_ranks.changed_region_cov}
            </div>
          </div>
          <div className="kpi">
            <div className="kpi-label">LightGBM Ranker</div>
            <div className="kpi-val" style={{ color: "var(--primary)" }}>
              Run #{commit.first_fail_ranks.lgbm_ranker}
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h2>
            <Cpu size={18} />
            Suspected RTL Regions (Ochiai Localization)
          </h2>
          <div>
            {commit.top1_hit ? (
              <span className="badge badge-pass">TOP-1 HIT</span>
            ) : commit.top3_hit ? (
              <span className="badge badge-info">TOP-3 HIT</span>
            ) : (
              <span className="badge badge-warn">MISSED TOP-3</span>
            )}
          </div>
        </div>

        {commit.localization.map((item) => {
          const isTrue = item.region === commit.region;
          return (
            <div className="bar-row" key={item.region}>
              <span className="mono">
                {item.region}{" "}
                {isTrue && <span className="badge badge-pass">TRUE</span>}
              </span>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{
                    width: `${Math.max(3, item.ochiai * 100)}%`,
                    background: isTrue ? "var(--green)" : "var(--primary)",
                  }}
                />
              </div>
              <span className="mono">{item.ochiai.toFixed(3)}</span>
            </div>
          );
        })}
      </div>

      <div className="card">
        <div className="card-header">
          <h2>
            <ListOrdered size={18} />
            Prioritized Test Queue &amp; Plain-English TreeSHAP Reasons
          </h2>
          <div className="controls">
            <div className="seg-group">
              <button
                className={`seg-btn ${filterFail === "all" ? "active" : ""}`}
                onClick={() => setFilterFail("all")}
              >
                All 49
              </button>
              <button
                className={`seg-btn ${filterFail === "fail" ? "active" : ""}`}
                onClick={() => setFilterFail("fail")}
              >
                Failing ({commit.num_failed})
              </button>
            </div>
            <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <Search size={14} color="var(--muted)" />
              <input
                type="text"
                placeholder="Search test name..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </div>
          </div>
        </div>

        <div className="table-wrap table-scroll">
          <table>
            <thead>
              <tr>
                <th>Rank</th>
                <th>Test</th>
                <th>Status</th>
                <th>Runtime</th>
                <th>Priority</th>
                <th>Why It Ranked Here</th>
              </tr>
            </thead>
            <tbody>
              {visibleTests.map((t) => {
                const drivers = (t.top_drivers || "")
                  .split(",")
                  .map((s) => s.trim())
                  .filter(Boolean);
                const pct = Math.max(6, Math.min(100, ((t.lgbm_score + maxScore) / (2 * maxScore)) * 100));
                return (
                  <tr key={t.test_id} className={t.failed ? "row-fail" : ""}>
                    <td className="mono">
                      <strong>#{t.rank}</strong>
                    </td>
                    <td className="mono">{t.test_id}</td>
                    <td>
                      <span className={`badge ${t.failed ? "badge-fail" : "badge-pass"}`}>
                        {t.failed ? "FAIL" : "PASS"}
                      </span>
                    </td>
                    <td className="mono">{t.runtime_s.toFixed(4)}s</td>
                    <td style={{ minWidth: 95 }}>
                      <div className="bar-track" style={{ height: 7, marginBottom: 3 }}>
                        <div
                          className="bar-fill"
                          style={{
                            width: `${pct}%`,
                            background: t.failed ? "var(--red)" : "var(--primary)",
                          }}
                        />
                      </div>
                      <span className="muted mono">{t.lgbm_score.toFixed(2)}</span>
                    </td>
                    <td>
                      <div>{t.explanation}</div>
                      {drivers.length > 0 && (
                        <div className="driver-chips">
                          {drivers.map((d) => (
                            <span className="chip" key={d}>
                              {d}
                            </span>
                          ))}
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

function ClusteringTab({ data }) {
  const [selectedId, setSelectedId] = useState(data.multi_bug_commits[0]?.change_id || "");
  const [clusterFilter, setClusterFilter] = useState("all");

  const commit = useMemo(
    () => data.multi_bug_commits.find((c) => c.change_id === selectedId) || data.multi_bug_commits[0],
    [data.multi_bug_commits, selectedId]
  );

  const clusterSummaries = useMemo(() => {
    if (!commit) return [];
    const grouped = new Map();
    for (const f of commit.failures) {
      if (!grouped.has(f.pred_cluster)) grouped.set(f.pred_cluster, []);
      grouped.get(f.pred_cluster).push(f);
    }
    return [...grouped.entries()]
      .sort((a, b) => a[0] - b[0])
      .map(([cid, items]) => {
        const causeCounts = {};
        for (const it of items) {
          causeCounts[it.true_bug_id] = (causeCounts[it.true_bug_id] || 0) + 1;
        }
        return { cid, count: items.length, causeCounts };
      });
  }, [commit]);

  const rows = useMemo(() => {
    if (!commit) return [];
    if (clusterFilter === "all") return commit.failures;
    return commit.failures.filter((f) => String(f.pred_cluster) === clusterFilter);
  }, [commit, clusterFilter]);

  if (!commit) return null;

  return (
    <div className="card">
      <div className="card-header">
        <h2>
          <GitBranch size={18} />
          Multi-Bug Failure-Log Clustering Explorer
        </h2>
        <div className="controls">
          <select
            value={commit.change_id}
            onChange={(e) => {
              setSelectedId(e.target.value);
              setClusterFilter("all");
            }}
          >
            {data.multi_bug_commits.map((c) => (
              <option key={c.change_id} value={c.change_id}>
                {c.change_id} — {c.bug_ids.join(" + ")} (ARI={c.commit_ari.toFixed(2)}, {c.n_failures} fails)
              </option>
            ))}
          </select>
          <span className="badge badge-info">Commit ARI: {commit.commit_ari.toFixed(3)}</span>
        </div>
      </div>

      <p className="muted" style={{ marginTop: 0 }}>
        Injected bugs: <code>{commit.bug_ids.join(" + ")}</code> &bull; Touched RTL regions:{" "}
        <code>{commit.changed_regions.join(", ")}</code>
      </p>

      <div className="cluster-cards">
        {clusterSummaries.map((c) => (
          <div className="cluster-card" key={c.cid}>
            <div className="cluster-card-head">
              <strong>Predicted Cluster {c.cid}</strong>
              <span className="badge badge-info">{c.count} failures</span>
            </div>
            <div className="driver-chips">
              {Object.entries(c.causeCounts).map(([cause, cnt]) => (
                <span className="chip" key={cause}>
                  {cause}: {cnt}
                </span>
              ))}
            </div>
          </div>
        ))}
      </div>

      <div className="controls" style={{ marginBottom: 14 }}>
        <div className="seg-group">
          <button
            className={`seg-btn ${clusterFilter === "all" ? "active" : ""}`}
            onClick={() => setClusterFilter("all")}
          >
            All ({commit.n_failures})
          </button>
          {clusterSummaries.map((c) => (
            <button
              key={c.cid}
              className={`seg-btn ${clusterFilter === String(c.cid) ? "active" : ""}`}
              onClick={() => setClusterFilter(String(c.cid))}
            >
              Cluster {c.cid} ({c.count})
            </button>
          ))}
        </div>
      </div>

      <div className="table-wrap table-scroll">
        <table>
          <thead>
            <tr>
              <th>Test</th>
              <th>Cluster</th>
              <th>True Root Cause</th>
              <th>Normalized Signature</th>
              <th>Raw Error Preview</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.test_id}>
                <td className="mono">{r.test_id}</td>
                <td>
                  <span className="badge badge-info">Cluster {r.pred_cluster}</span>
                </td>
                <td className="mono">
                  <span className="badge badge-warn">{r.true_bug_id}</span>
                </td>
                <td className="mono">{r.failure_signature}</td>
                <td className="muted">{r.raw_error}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function App() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [tab, setTab] = useState("overview");
  const [dark, setDark] = useState(true);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
  }, [dark]);

  useEffect(() => {
    fetch("/dashboard_data.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then(setData)
      .catch((err) => setError(String(err)));
  }, []);

  if (error) {
    return <div className="app-shell">Failed to load dashboard_data.json: {error}</div>;
  }
  if (!data) {
    return <div className="app-shell">Loading verification data...</div>;
  }

  const mf = data.metadata;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-row">
          <div className="brand-icon">
            <Cpu size={22} />
          </div>
          <div>
            <h1>AI-Powered Predictive Verification Platform</h1>
            <p>PicoRV32 RISC-V &bull; Verilator + cocotb &bull; Leakage-Safe Test Ranking &amp; Multi-Bug Triage</p>
          </div>
        </div>

        <div className="topbar-right">
          <span className="pill">RTL {mf.rtl_pinned_commit.slice(0, 8)}</span>
          <span className="pill">{mf.dataset_rows} rows</span>
          <span className="pill">LightGBM {mf.packages.lightgbm}</span>
          <button className="theme-btn" onClick={() => setDark((d) => !d)}>
            {dark ? <Sun size={14} /> : <Moon size={14} />}
            {dark ? "Light" : "Dark"}
          </button>
        </div>
      </header>

      <nav className="tabs">
        <button className={`tab-btn ${tab === "overview" ? "active" : ""}`} onClick={() => setTab("overview")}>
          <BarChart3 size={15} />
          Benchmarks &amp; CIs
        </button>
        <button className={`tab-btn ${tab === "ranker" ? "active" : ""}`} onClick={() => setTab("ranker")}>
          <ListOrdered size={15} />
          Test Ranker &amp; Explanations
        </button>
        <button className={`tab-btn ${tab === "clusters" ? "active" : ""}`} onClick={() => setTab("clusters")}>
          <Layers size={15} />
          Multi-Bug Log Clusters
        </button>
      </nav>

      {tab === "overview" && <OverviewTab data={data} />}
      {tab === "ranker" && <CommitExplorerTab data={data} />}
      {tab === "clusters" && <ClusteringTab data={data} />}
    </div>
  );
}
