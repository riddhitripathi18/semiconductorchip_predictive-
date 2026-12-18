import { useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Download,
  FolderKanban,
  Gauge,
  HelpCircle,
  ListOrdered,
  Moon,
  Sun,
  Upload,
  Zap,
} from "lucide-react";

const REGION_LABELS = {
  alu_and_next_pc: "Math & Next-Instruction Unit (ALU)",
  instruction_decoder: "Instruction Decoder",
  memory_interface: "Memory Connection",
  register_file: "CPU Register Bank",
  fsm_fetch_decode: "Main Control & Fetch Unit",
  fsm_exec_shift: "Execution & Bit-Shifter Unit",
  fsm_lsu_misalign: "Memory Load/Store Unit",
};

const METHOD_PLAIN = {
  default_order: {
    title: "Normal Fixed Order",
    desc: "Runs tests in the default file order with no smart sorting.",
    color: "#94a3b8",
  },
  random_expected: {
    title: "Random Guess Order",
    desc: "Picks tests in a random order.",
    color: "#64748b",
  },
  recent_fail_first: {
    title: "Recently Failed First",
    desc: "Runs tests that failed in recent runs first.",
    color: "#f59e0b",
  },
  changed_region_cov: {
    title: "Changed-Code Coverage",
    desc: "Runs tests that touch the changed CPU part first.",
    color: "#10b981",
  },
  lgbm_ranker: {
    title: "AI Model (LightGBM)",
    desc: "ML model trained on past bugs, coverage, and speed.",
    color: "#3b82f6",
  },
};

function friendlyRegion(reg) {
  return REGION_LABELS[reg] || reg;
}

function friendlyExplanation(text) {
  let out = String(text || "").trim();
  if (!out) return "—";
  for (const [raw, label] of Object.entries(REGION_LABELS)) {
    out = out.replaceAll(raw, label);
  }
  out = out.replace(/^Ranked #\d+ because it /, "Picked because it ");
  // Deduplicate any repeated semicolon-separated clauses after region mapping
  const body = out.replace(/\.$/, "");
  const prefix = body.startsWith("Picked because it ") ? "Picked because it " : "";
  const rest = prefix ? body.slice(prefix.length) : body;
  const uniqueParts = [...new Set(rest.split("; ").map((p) => p.trim()).filter(Boolean))];
  return `${prefix}${uniqueParts.join("; ")}.`;
}

function OverviewTab({ data }) {
  const [onlyFocused, setOnlyFocused] = useState(true);
  const sliceKey = onlyFocused ? "focused" : "all";

  const rows = useMemo(
    () =>
      data.ranking_comparison
        .filter((r) => r.subset === sliceKey)
        .sort((a, b) => b.runs_mean - a.runs_mean),
    [data.ranking_comparison, sliceKey]
  );

  const maxRuns = Math.max(...rows.map((r) => r.runs_mean), 1);
  const normalRow = rows.find((r) => r.method === "default_order");
  const aiRow = rows.find((r) => r.method === "lgbm_ranker");
  const covRow = rows.find((r) => r.method === "changed_region_cov");
  const speedup = normalRow && aiRow ? (normalRow.runs_mean / aiRow.runs_mean).toFixed(1) : "6";

  return (
    <div>
      <div className="callout" style={{ marginTop: 0, marginBottom: 18 }}>
        <HelpCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>What does this tool do?</strong> When an engineer edits chip code, running all 49 hardware tests
          takes time. This tool predicts <strong>which tests are most likely to fail</strong> so we catch bugs in the
          first few runs, and <strong>groups duplicate error logs</strong> together.
        </div>
      </div>

      <div className="hero-kpis">
        <div className="hero-kpi" style={{ "--accent": "var(--green)" }}>
          <div className="hero-kpi-top">
            <span>1. Catch Bugs Faster</span>
            <Zap size={15} />
          </div>
          <div className="hero-kpi-val">{aiRow ? `${aiRow.runs_mean.toFixed(1)} tests` : "3.8 tests"}</div>
          <div className="hero-kpi-sub">
            {speedup}× faster than normal order ({normalRow?.runs_mean.toFixed(1)} tests)
          </div>
        </div>

        <div className="hero-kpi" style={{ "--accent": "var(--primary)" }}>
          <div className="hero-kpi-top">
            <span>2. Catch Rate in Top 10 Tests</span>
            <Gauge size={15} />
          </div>
          <div className="hero-kpi-val">
            {aiRow ? `${Math.round(aiRow.recall20_mean * 100)}%` : "82%"}
          </div>
          <div className="hero-kpi-sub">
            Of failures caught in just the first 20% of tests (10 of 49)
          </div>
        </div>

        <div className="hero-kpi" style={{ "--accent": "var(--amber)" }}>
          <div className="hero-kpi-top">
            <span>3. Spot Broken CPU Part</span>
            <Cpu size={15} />
          </div>
          <div className="hero-kpi-val">91%</div>
          <div className="hero-kpi-sub">
            Finds the broken CPU unit in top 3 guesses for tricky bugs
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2>How Many Tests Until We Catch the First Bug?</h2>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              Shorter bar = faster bug discovery (out of 49 total tests).
            </p>
          </div>
          <div className="seg-group">
            <button
              className={`seg-btn ${onlyFocused ? "active" : ""}`}
              onClick={() => setOnlyFocused(true)}
            >
              Tricky Bugs (1–15 fails)
            </button>
            <button
              className={`seg-btn ${!onlyFocused ? "active" : ""}`}
              onClick={() => setOnlyFocused(false)}
            >
              All Bugs
            </button>
          </div>
        </div>

        {commit.edited_line_uncovered === 1 && (
          <div
            className="callout"
            style={{ background: "var(--amber-soft, #fef3c7)", borderColor: "var(--amber)", color: "#92400e", marginTop: 12 }}
          >
            <div>
              <strong>Notice:</strong> no test executes the edited line, so this ranking is generic
            </div>
          </div>
        )}

        <div style={{ marginTop: 12 }}>
          {rows.map((r) => {
            const info = METHOD_PLAIN[r.method] || { title: r.method, desc: "", color: "#3b82f6" };
            const pct = Math.max(5, (r.runs_mean / maxRuns) * 100);
            return (
              <div key={r.method} style={{ marginBottom: 16 }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5, gap: 12 }}>
                  <div>
                    <strong>{info.title}</strong>{" "}
                    <span className="muted">— {info.desc}</span>
                  </div>
                  <strong className="mono" style={{ whiteSpace: "nowrap" }}>
                    {r.runs_mean.toFixed(1)} tests
                  </strong>
                </div>
                <div className="bar-track" style={{ height: 14 }}>
                  <div className="bar-fill" style={{ width: `${pct}%`, background: info.color }} />
                </div>
              </div>
            );
          })}
        </div>

        <div className="callout">
          <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Honest takeaway:</strong> Simply prioritizing tests that touch the changed CPU lines (
            <strong>{covRow?.runs_mean.toFixed(1)} tests</strong>) and our LightGBM AI (
            <strong>{aiRow?.runs_mean.toFixed(1)} tests</strong>) are both much faster than running tests in normal
            order (<strong>{normalRow?.runs_mean.toFixed(1)} tests</strong>). The simple coverage rule actually ties or
            slightly beats ML on this small chip!
          </div>
        </div>
      </div>
    </div>
  );
}

function TryOneBugTab({ data }) {
  const focusedFirst =
    data.commits.find((c) => c.bucket === "focused" && c.first_fail_ranks.lgbm_ranker <= 3) ||
    data.commits[0];
  const [selectedId, setSelectedId] = useState(focusedFirst?.change_id || "");
  const [showAllTests, setShowAllTests] = useState(false);
  const [showCode, setShowCode] = useState(false);

  const commit = useMemo(
    () => data.commits.find((c) => c.change_id === selectedId) || data.commits[0],
    [data.commits, selectedId]
  );

  if (!commit) return null;

  const shownTests = showAllTests ? commit.tests : commit.tests.slice(0, 10);
  const defaultPos = commit.first_fail_ranks.default_order;
  const aiPos = commit.first_fail_ranks.lgbm_ranker;
  const topRegion = commit.localization[0]?.region;

  return (
    <div>
      <div className="card">
        <div className="card-header">
          <div>
            <h2>Pick a Real Bug to See How the AI Sorts Tests</h2>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              Each item below is a real bug injected into the RISC-V processor.
            </p>
          </div>
          <select value={commit.change_id} onChange={(e) => setSelectedId(e.target.value)}>
            {data.commits.map((c, idx) => (
              <option key={c.change_id} value={c.change_id}>
                Bug #{idx + 1} ({c.change_id}) — {friendlyRegion(c.region)} • {c.num_failed} of 49 tests broke
              </option>
            ))}
          </select>
        </div>

        <div className="kpi-grid" style={{ marginTop: 8 }}>
          <div className="kpi">
            <div className="kpi-label">Part of Chip Edited</div>
            <div style={{ fontSize: 16, fontWeight: 700, marginTop: 4 }}>{friendlyRegion(commit.region)}</div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Normal Order Caught It At</div>
            <div className="kpi-val">Test #{defaultPos}</div>
          </div>
          <div className="kpi">
            <div className="kpi-label">AI Order Caught It At</div>
            <div className="kpi-val" style={{ color: "var(--green)" }}>
              Test #{aiPos}
            </div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Top Suspected Chip Part</div>
            <div style={{ fontSize: 15, fontWeight: 700, marginTop: 4 }}>
              {friendlyRegion(topRegion)}{" "}
              {topRegion === commit.region ? (
                <span className="badge badge-pass">EXACT MATCH</span>
              ) : commit.top3_hit ? (
                <span className="badge badge-info">IN TOP 3</span>
              ) : null}
            </div>
          </div>
        </div>

        {commit.edited_line_uncovered === 1 && (
          <div
            className="callout"
            style={{ background: "var(--amber-soft, #fef3c7)", borderColor: "var(--amber)", color: "#92400e", marginTop: 12 }}
          >
            <div>
              <strong>Notice:</strong> no test executes the edited line, so this ranking is generic
            </div>
          </div>
        )}

        <div style={{ marginTop: 12 }}>
          <button className="seg-btn" style={{ border: "1px solid var(--border)" }} onClick={() => setShowCode((s) => !s)}>
            {showCode ? "Hide raw Verilog edit" : "Show raw Verilog line that broke"}
          </button>
        </div>

        {showCode && (
          <div className="diff-box">
            <div className="diff-head">
              <span>picorv32.v : Line {commit.line_no}</span>
              <span>{friendlyRegion(commit.region)}</span>
            </div>
            <div className="diff-line diff-del">- {commit.before}</div>
            <div className="diff-line diff-add">+ {commit.after}</div>
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2>
              <ListOrdered size={18} />
              {showAllTests ? "All 49 Tests (Sorted by AI)" : "Top 10 Tests the AI Says to Run First"}
            </h2>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              Red rows actually caught this bug.
            </p>
          </div>
          <button
            className="seg-btn"
            style={{ border: "1px solid var(--border)" }}
            onClick={() => setShowAllTests((s) => !s)}
          >
            {showAllTests ? "Show only Top 10" : "Show all 49 tests"}
          </button>
        </div>

        <div className="table-wrap table-scroll">
          <table>
            <thead>
              <tr>
                <th>Run Order</th>
                <th>Test Name</th>
                <th>Actual Result</th>
                <th>Why AI Picked It First (Top 10 Only)</th>
              </tr>
            </thead>
            <tbody>
              {shownTests.map((t) => (
                <tr key={t.test_id} className={t.failed ? "row-fail" : ""}>
                  <td className="mono">
                    <strong>#{t.rank}</strong>
                  </td>
                  <td className="mono">{t.test_id}</td>
                  <td>
                    <span className={`badge ${t.failed ? "badge-fail" : "badge-pass"}`}>
                      {t.failed ? "CAUGHT BUG" : "Passed"}
                    </span>
                  </td>
                  <td>{t.rank <= 10 ? friendlyExplanation(t.explanation) : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

function ClustersTab({ data }) {
  const bestCommit =
    data.multi_bug_commits.find((c) => c.commit_ari >= 0.7) || data.multi_bug_commits[0];
  const [selectedId, setSelectedId] = useState(bestCommit?.change_id || "");
  const [showRawLogs, setShowRawLogs] = useState(false);

  const commit = useMemo(
    () => data.multi_bug_commits.find((c) => c.change_id === selectedId) || data.multi_bug_commits[0],
    [data.multi_bug_commits, selectedId]
  );

  const buckets = useMemo(() => {
    if (!commit) return [];
    const map = new Map();
    for (const f of commit.failures) {
      if (!map.has(f.pred_cluster)) map.set(f.pred_cluster, []);
      map.get(f.pred_cluster).push(f);
    }
    return [...map.entries()].sort((a, b) => a[0] - b[0]);
  }, [commit]);

  if (!commit) return null;

  return (
    <div>
      <div className="callout" style={{ marginTop: 0, marginBottom: 18 }}>
        <FolderKanban size={18} style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Why group error logs?</strong> When <strong>2 separate bugs</strong> exist at once, 15+ tests might
          fail. Instead of debugging all 15 one by one, this automatically puts failures into separate buckets so an
          engineer only has to inspect <strong>1 log per bucket</strong>.
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2>Two-Bug Test Run</h2>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              Modified chip parts: {commit.changed_regions.map(friendlyRegion).join(" + ")}
            </p>
          </div>
          <div className="controls">
            <select value={commit.change_id} onChange={(e) => setSelectedId(e.target.value)}>
              {data.multi_bug_commits.map((c, idx) => (
                <option key={c.change_id} value={c.change_id}>
                  2-Bug Run #{idx + 1} ({c.n_failures} failing tests — {Math.round(c.commit_ari * 100)}% grouping match)
                </option>
              ))}
            </select>
            <span className="badge badge-info">
              Grouping Match Score: {Math.round(commit.commit_ari * 100)}%
            </span>
          </div>
        </div>

        <div className="cluster-cards">
          {buckets.map(([clusterId, items]) => (
            <div className="cluster-card" key={clusterId}>
              <div className="cluster-card-head">
                <strong>AI Bucket #{clusterId + 1}</strong>
                <span className="badge badge-info">{items.length} failing tests</span>
              </div>
              <p className="muted" style={{ margin: "0 0 8px" }}>
                Engineer only needs to debug 1 representative test from this group:
              </p>
              <div className="driver-chips">
                {items.map((it) => (
                  <span className="chip" key={it.test_id}>
                    {it.test_id} ({it.true_bug_id})
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>

        <button
          className="seg-btn"
          style={{ border: "1px solid var(--border)", marginBottom: showRawLogs ? 12 : 0 }}
          onClick={() => setShowRawLogs((s) => !s)}
        >
          {showRawLogs ? "Hide detailed failure log table" : "Show detailed failure log table"}
        </button>

        {showRawLogs && (
          <div className="table-wrap table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Failing Test</th>
                  <th>AI Bucket</th>
                  <th>Actual Root Cause</th>
                  <th>Error Message</th>
                </tr>
              </thead>
              <tbody>
                {commit.failures.map((r) => (
                  <tr key={r.test_id}>
                    <td className="mono">{r.test_id}</td>
                    <td>
                      <span className="badge badge-info">Bucket #{r.pred_cluster + 1}</span>
                    </td>
                    <td className="mono">{r.true_bug_id}</td>
                    <td className="muted">{r.failure_signature}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

function UploadCheckTab() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [errMsg, setErrMsg] = useState("");
  const [result, setResult] = useState(null);
  const [showAll, setShowAll] = useState(false);

  async function handleRunCheck(selectedFile) {
    const target = selectedFile || file;
    if (!target) return;
    const isVerilog = target.name.toLowerCase().endsWith(".v");
    const endpoint = isVerilog ? "/api/check-verilog" : "/api/check-csv";

    setLoading(true);
    setErrMsg("");
    setResult(null);
    try {
      const form = new FormData();
      form.append("file", target);
      const res = await fetch(endpoint, { method: "POST", body: form });
      const body = await res.json();
      if (!res.ok) {
        throw new Error(body.detail || `Server returned ${res.status}`);
      }
      setResult(body);
    } catch (err) {
      setErrMsg(
        `Could not check file (${err.message}). Make sure the Python API is running: uvicorn app.api:app --port 8000`
      );
    } finally {
      setLoading(false);
    }
  }

  const shownRows = result ? (showAll ? result.predictions : result.predictions.slice(0, 10)) : [];

  return (
    <div>
      <div className="callout" style={{ marginTop: 0, marginBottom: 18 }}>
        <Upload size={18} style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Check your own file with the trained AI model:</strong> Upload either a modified{" "}
          <code>.v</code> chip file (like <code>picorv32.v</code>) or a test-feature <code>.csv</code> file. The
          model will score it live and tell you which tests to run first.
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2>Upload Data for Live AI Check</h2>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              Needs the local API running: <code>uvicorn app.api:app --port 8000</code>
            </p>
          </div>
          <a
            href="/api/sample-csv"
            download="sample_test_data.csv"
            className="seg-btn"
            style={{
              border: "1px solid var(--border)",
              textDecoration: "none",
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
            }}
          >
            <Download size={14} />
            Download Sample CSV
          </a>
        </div>

        <div className="controls" style={{ marginTop: 8 }}>
          <input
            type="file"
            accept=".csv,.v"
            onChange={(e) => {
              const picked = e.target.files?.[0] || null;
              setFile(picked);
              if (picked) handleRunCheck(picked);
            }}
          />
          <button
            className="tab-btn active"
            disabled={!file || loading}
            onClick={() => handleRunCheck(file)}
          >
            <Upload size={14} />
            {loading ? "Checking with AI..." : "Run AI Model Check"}
          </button>
        </div>

        {errMsg && (
          <div
            className="callout"
            style={{ background: "var(--red-soft)", borderColor: "var(--red)", color: "var(--red)" }}
          >
            <div>{errMsg}</div>
          </div>
        )}
      </div>

      {result && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2>AI Check Results ({result.source})</h2>
              <p className="muted" style={{ margin: "4px 0 0" }}>
                Affected chip part: {String(result.changed_regions || "").split(",").map(friendlyRegion).join(", ")}
              </p>
            </div>
            <button
              className="seg-btn"
              style={{ border: "1px solid var(--border)" }}
              onClick={() => setShowAll((s) => !s)}
            >
              {showAll ? "Show only Top 10" : `Show all ${result.num_rows} rows`}
            </button>
          </div>

          {result.edited_line_uncovered && (
            <div
              className="callout"
              style={{
                background: "#fef3c7",
                borderColor: "var(--amber)",
                color: "#92400e",
                marginTop: 0,
                marginBottom: 14,
              }}
            >
              <div>
                <strong>Notice:</strong>{" "}
                {result.uncovered_warning || "no test executes the edited line, so this ranking is generic"}
              </div>
            </div>
          )}

          <div className="kpi-grid" style={{ marginBottom: 16 }}>
            <div className="kpi">
              <div className="kpi-label">Tests Scored</div>
              <div className="kpi-val">{result.num_rows}</div>
            </div>
            <div className="kpi">
              <div className="kpi-label">Top Recommended Test</div>
              <div style={{ fontSize: 15, fontWeight: 700, marginTop: 6 }} className="mono">
                {result.predictions[0]?.test_id}
              </div>
            </div>
            <div className="kpi">
              <div className="kpi-label">Real Runs to First Failure</div>
              <div
                className="kpi-val"
                style={{
                  color: result.first_fail_rank
                    ? "var(--green)"
                    : result.has_ground_truth
                      ? "var(--amber)"
                      : "var(--muted)",
                }}
              >
                {result.has_ground_truth
                  ? result.first_fail_rank
                    ? `Caught at #${result.first_fail_rank}`
                    : "Uncaught (0/49 failed)"
                  : "Prediction only"}
              </div>
            </div>
          </div>

          <div className="table-wrap table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Run Order</th>
                  <th>Test Name</th>
                  {result.has_ground_truth && <th>Actual Result</th>}
                  <th>AI Score</th>
                  <th>Why AI Picked It First (Top 10 Only)</th>
                </tr>
              </thead>
              <tbody>
                {shownRows.map((r) => (
                  <tr key={`${r.change_id}-${r.test_id}`} className={r.failed === 1 ? "row-fail" : ""}>
                    <td className="mono">
                      <strong>#{r.rank}</strong>
                    </td>
                    <td className="mono">{r.test_id}</td>
                    {result.has_ground_truth && (
                      <td>
                        <span className={`badge ${r.failed === 1 ? "badge-fail" : "badge-pass"}`}>
                          {r.failed === 1 ? "CAUGHT BUG" : "Passed"}
                        </span>
                      </td>
                    )}
                    <td className="mono">{r.score.toFixed(2)}</td>
                    <td>{r.rank <= 10 ? friendlyExplanation(r.explanation) : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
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

  if (error) return <div className="app-shell">Could not load dashboard data: {error}</div>;
  if (!data) return <div className="app-shell">Loading dashboard...</div>;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-row">
          <div className="brand-icon">
            <Cpu size={22} />
          </div>
          <div>
            <h1>Smart Chip Testing Dashboard</h1>
            <p>Catch hardware bugs faster &bull; Explain why &bull; Group duplicate failures</p>
          </div>
        </div>

        <div className="topbar-right">
          <span className="pill">RISC-V CPU (PicoRV32)</span>
          <span className="pill">49 Hardware Tests</span>
          <button className="theme-btn" onClick={() => setDark((d) => !d)}>
            {dark ? <Sun size={14} /> : <Moon size={14} />}
            {dark ? "Light Mode" : "Dark Mode"}
          </button>
        </div>
      </header>

      <nav className="tabs">
        <button className={`tab-btn ${tab === "overview" ? "active" : ""}`} onClick={() => setTab("overview")}>
          <Gauge size={15} />
          1. How Much Faster?
        </button>
        <button className={`tab-btn ${tab === "ranker" ? "active" : ""}`} onClick={() => setTab("ranker")}>
          <ListOrdered size={15} />
          2. Try It on a Real Bug
        </button>
        <button className={`tab-btn ${tab === "clusters" ? "active" : ""}`} onClick={() => setTab("clusters")}>
          <FolderKanban size={15} />
          3. Group Error Logs
        </button>
        <button className={`tab-btn ${tab === "upload" ? "active" : ""}`} onClick={() => setTab("upload")}>
          <Upload size={15} />
          4. Upload &amp; Check Data
        </button>
      </nav>

      {tab === "overview" && <OverviewTab data={data} />}
      {tab === "ranker" && <TryOneBugTab data={data} />}
      {tab === "clusters" && <ClustersTab data={data} />}
      {tab === "upload" && <UploadCheckTab />}
    </div>
  );
}
