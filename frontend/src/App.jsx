import { useEffect, useMemo, useState } from "react";
import { BarChart3, Cpu, GitBranch, Layers, ListOrdered, Search } from "lucide-react";

const METHOD_COLORS = {
  default_order: "#94a3b8",
  random_expected: "#64748b",
  recent_fail_first: "#d97706",
  changed_region_cov: "#16a34a",
  lgbm_ranker: "#2563eb",
};

function OverviewTab({ data }) {
  const [slice, setSlice] = useState("all");
  const [clustSet, setClustSet] = useState("all");

  const rankingRows = useMemo(
    () => data.ranking_comparison.filter((r) => r.subset === slice),
    [data.ranking_comparison, slice]
  );

  const maxRuns = useMemo(
    () => Math.max(...rankingRows.map((r) => r.runs_mean), 1),
    [rankingRows]
  );

  const clustRows = clustSet === "all" ? data.clustering_all : data.clustering_unambiguous;

  return (
    <div>
      <div className="card">
        <h2>
          <BarChart3 size={18} />
          1. Test Prioritization Benchmark (Held-Out Test Split)
        </h2>
        <div className="controls">
          <span className="muted">Failure spread slice:</span>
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

        <div style={{ marginBottom: 14 }}>
          {rankingRows.map((r) => (
            <div className="bar-row" key={r.method}>
              <span className="mono">{r.method}</span>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{
                    width: `${Math.max(4, (r.runs_mean / maxRuns) * 100)}%`,
                    background: METHOD_COLORS[r.method] || "#2563eb",
                  }}
                />
              </div>
              <span className="mono">{r.runs_mean} runs</span>
            </div>
          ))}
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Method</th>
                <th>Runs to 1st Fail</th>
                <th>95% CI</th>
                <th>TTFF (s)</th>
                <th>Recall@10%</th>
                <th>Recall@20%</th>
              </tr>
            </thead>
            <tbody>
              {rankingRows.map((r) => (
                <tr key={r.method}>
                  <td className="mono">{r.method}</td>
                  <td>
                    <strong>{r.runs_mean}</strong>
                  </td>
                  <td className="mono">{r.runs_ci95}</td>
                  <td className="mono">{r.ttff_s_mean}s</td>
                  <td>{(r.recall10_mean * 100).toFixed(1)}%</td>
                  <td>{(r.recall20_mean * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="callout">
          <strong>Honest finding:</strong> Both <code>changed_region_cov</code> (2.50 runs all / 3.09 focused) and{" "}
          <code>lgbm_ranker</code> (2.81 runs all / 3.64 focused) beat <code>recent_fail_first</code> (8.62) and{" "}
          <code>default_order</code> (18.44), but their 95% confidence intervals overlap—coverage overlap does most of
          the heavy lifting.
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2>
            <Layers size={18} />
            2. Multi-Bug Failure Clustering (ARI)
          </h2>
          <div className="controls">
            {[
              ["all", "All multi-bug (n=25)"],
              ["unambiguous", "Unambiguous 2-cause (n=11)"],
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
          <h2>
            <Cpu size={18} />
            3. Bonus: Ochiai RTL Localization
          </h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Slice</th>
                  <th>Commits</th>
                  <th>Top-1 Accuracy</th>
                  <th>Top-3 Accuracy</th>
                </tr>
              </thead>
              <tbody>
                {data.localization_summary.map((r) => (
                  <tr key={r.slice}>
                    <td>{r.slice}</td>
                    <td>{r.commits}</td>
                    <td>
                      <strong>{(r.top1_accuracy * 100).toFixed(1)}%</strong>
                    </td>
                    <td>
                      <strong>{(r.top3_accuracy * 100).toFixed(1)}%</strong>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted" style={{ marginTop: 12 }}>
            Random chance across 7 active PicoRV32 RTL regions: Top-1 = 14.3%, Top-3 = 42.9%.
          </p>
        </div>
      </div>
    </div>
  );
}

function CommitExplorerTab({ data }) {
  const [selectedId, setSelectedId] = useState(data.commits[0]?.change_id || "");
  const [filterFail, setFilterFail] = useState("all");
  const [query, setQuery] = useState("");

  const commit = useMemo(
    () => data.commits.find((c) => c.change_id === selectedId) || data.commits[0],
    [data.commits, selectedId]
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

  return (
    <div>
      <div className="card">
        <div className="controls">
          <label>
            <strong>Held-Out Commit:</strong>{" "}
            <select value={commit.change_id} onChange={(e) => setSelectedId(e.target.value)}>
              {data.commits.map((c) => (
                <option key={c.change_id} value={c.change_id}>
                  {c.change_id} — {c.region} ({c.bucket}, {c.num_failed} fails)
                </option>
              ))}
            </select>
          </label>
          <span className={`badge ${commit.bucket === "focused" ? "badge-info" : "badge-warn"}`}>
            {commit.bucket.toUpperCase()} ({commit.num_failed}/49 failed)
          </span>
          <span className="muted">
            Region: <code>{commit.region}</code> | Line {commit.line_no} | <code>{commit.op_type}</code>
          </span>
        </div>

        <div className="diff-box">
          <div className="diff-del">- {commit.before}</div>
          <div className="diff-add">+ {commit.after}</div>
        </div>

        <div className="kpi-grid">
          <div className="kpi">
            <div className="kpi-label">Default Suite Order</div>
            <div className="kpi-val">Run #{commit.first_fail_ranks.default_order}</div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Recent-Fail Baseline</div>
            <div className="kpi-val">Run #{commit.first_fail_ranks.recent_fail_first}</div>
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
        <h2>
          <Cpu size={18} />
          Suspected RTL Regions (Ochiai Bug Localization)
        </h2>
        {commit.localization.map((item) => {
          const isTrue = item.region === commit.region;
          return (
            <div className="bar-row" key={item.region}>
              <span className="mono">
                {item.region} {isTrue ? "★" : ""}
              </span>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{
                    width: `${Math.max(2, item.ochiai * 100)}%`,
                    background: isTrue ? "var(--green)" : "var(--primary)",
                  }}
                />
              </div>
              <span className="mono">{item.ochiai.toFixed(3)}</span>
            </div>
          );
        })}
        <p className="muted" style={{ marginTop: 8 }}>
          ★ marks the true mutated RTL region (<code>{commit.region}</code>).
        </p>
      </div>

      <div className="card">
        <h2>
          <ListOrdered size={18} />
          Prioritized Test Queue & Plain-English Reasons
        </h2>
        <div className="controls">
          <button
            className={`seg-btn ${filterFail === "all" ? "active" : ""}`}
            onClick={() => setFilterFail("all")}
          >
            All 49 Tests
          </button>
          <button
            className={`seg-btn ${filterFail === "fail" ? "active" : ""}`}
            onClick={() => setFilterFail("fail")}
          >
            Failing Only ({commit.num_failed})
          </button>
          <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <Search size={14} />
            <input
              type="text"
              placeholder="Filter test name..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Rank</th>
                <th>Test</th>
                <th>Status</th>
                <th>Runtime</th>
                <th>Score</th>
                <th>Plain-English Explanation (TreeSHAP)</th>
              </tr>
            </thead>
            <tbody>
              {visibleTests.map((t) => (
                <tr key={t.test_id}>
                  <td>#{t.rank}</td>
                  <td className="mono">{t.test_id}</td>
                  <td>
                    <span className={`badge ${t.failed ? "badge-fail" : "badge-pass"}`}>
                      {t.failed ? "FAIL" : "PASS"}
                    </span>
                  </td>
                  <td className="mono">{t.runtime_s.toFixed(4)}s</td>
                  <td className="mono">{t.lgbm_score.toFixed(2)}</td>
                  <td>{t.explanation}</td>
                </tr>
              ))}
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

  const clusterIds = useMemo(() => {
    if (!commit) return [];
    return [...new Set(commit.failures.map((f) => f.pred_cluster))].sort((a, b) => a - b);
  }, [commit]);

  const rows = useMemo(() => {
    if (!commit) return [];
    if (clusterFilter === "all") return commit.failures;
    return commit.failures.filter((f) => String(f.pred_cluster) === clusterFilter);
  }, [commit, clusterFilter]);

  if (!commit) return null;

  return (
    <div className="card">
      <h2>
        <GitBranch size={18} />
        Multi-Bug Failure-Log Clustering Explorer
      </h2>
      <div className="controls">
        <label>
          <strong>Multi-Bug Commit:</strong>{" "}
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
        </label>
        <span className="badge badge-info">ARI: {commit.commit_ari.toFixed(3)}</span>
        <span className="muted">
          Regions: <code>{commit.changed_regions.join(", ")}</code>
        </span>
      </div>

      <div className="controls">
        <button
          className={`seg-btn ${clusterFilter === "all" ? "active" : ""}`}
          onClick={() => setClusterFilter("all")}
        >
          All Clusters ({commit.n_failures})
        </button>
        {clusterIds.map((cid) => (
          <button
            key={cid}
            className={`seg-btn ${clusterFilter === String(cid) ? "active" : ""}`}
            onClick={() => setClusterFilter(String(cid))}
          >
            Cluster {cid}
          </button>
        ))}
      </div>

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Test</th>
              <th>Predicted Cluster</th>
              <th>True Bug ID</th>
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
                <td className="mono">{r.true_bug_id}</td>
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
        <div>
          <h1>AI-Powered Predictive Verification Platform</h1>
          <p>PicoRV32 RISC-V Core • Verilator + cocotb • Leakage-Safe Ranking, Explanations & Multi-Bug Clustering</p>
        </div>
        <div className="meta-pills">
          <span className="pill">RTL {mf.rtl_pinned_commit.slice(0, 8)}</span>
          <span className="pill">Rows {mf.dataset_rows}</span>
          <span className="pill">LightGBM {mf.packages.lightgbm}</span>
          <span className="pill">100% Local</span>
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
