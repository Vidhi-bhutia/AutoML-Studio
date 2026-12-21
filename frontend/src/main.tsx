import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes, useNavigate } from "react-router-dom";
import {
  Activity, BarChart3, BrainCircuit, Database, LayoutDashboard, LogOut, Moon, Plus,
  Settings, Sun, Trash2, Upload, WandSparkles
} from "lucide-react";
import "./styles.css";

const API = "/api";

function handleUnauthorized(response: Response, token: string | null, path: string) {
  if (response.status !== 401 || !token || path.startsWith("/auth/")) return;
  localStorage.removeItem("automl_token");
  window.dispatchEvent(new CustomEvent("automl:unauthorized"));
}

async function api(path: string, options: RequestInit = {}) {
  const token = localStorage.getItem("automl_token");
  const headers = new Headers(options.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (options.body && !(options.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const response = await fetch(`${API}${path}`, { ...options, headers });
  handleUnauthorized(response, token, path);
  const body = await response.json().catch(() => ({ detail: response.statusText }));
  if (!response.ok) {
    let message = "Request failed";
    if (typeof body.detail === "string") message = body.detail;
    if (Array.isArray(body.detail) && body.detail[0]?.msg) message = body.detail.map((item: any) => item.msg).join("; ");
    throw new Error(message);
  }
  return body;
}

async function downloadModel(modelId: string, modelName: string) {
  const token = localStorage.getItem("automl_token");
  const response = await fetch(`${API}/models/${modelId}/export`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  handleUnauthorized(response, token, `/models/${modelId}/export`);
  if (!response.ok) throw new Error("Unable to download the trained model");
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${modelName.replace(/[^a-z0-9]+/gi, "-").toLowerCase()}.joblib`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

async function downloadCsv(path: string, filename: string) {
  const token = localStorage.getItem("automl_token");
  const response = await fetch(`${API}${path}`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  handleUnauthorized(response, token, path);
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(typeof body.detail === "string" ? body.detail : "Unable to download the results");
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function IconButton({ children, label, onClick }: { children: React.ReactNode; label: string; onClick?: () => void }) {
  return <button className="icon-button" title={label} aria-label={label} onClick={onClick}>{children}</button>;
}

function Layout({ children, onLogout }: { children: React.ReactNode; onLogout: () => void }) {
  const [dark, setDark] = React.useState(false);
  React.useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
  }, [dark]);
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand"><div className="brand-mark"><BrainCircuit size={20} /></div><span>AutoML <b>Studio</b></span></div>
        <nav>
          <NavLink to="/" end><LayoutDashboard size={18}/>Overview</NavLink>
          <NavLink to="/projects"><Database size={18}/>Projects</NavLink>
          <NavLink to="/datasets"><Upload size={18}/>Datasets</NavLink>
          <NavLink to="/experiments"><Activity size={18}/>Experiments</NavLink>
          <NavLink to="/models"><BarChart3 size={18}/>Models</NavLink>
        </nav>
        <div className="sidebar-foot">
          <NavLink to="/settings"><Settings size={18}/>Settings</NavLink>
        </div>
      </aside>
      <main>
        <header className="topbar">
          <div><span className="workspace-label">Workspace</span><b>Personal workspace</b></div>
          <div className="top-actions">
            <IconButton label={dark ? "Use light mode" : "Use dark mode"} onClick={() => setDark(!dark)}>{dark ? <Sun size={17}/> : <Moon size={17}/>}</IconButton>
            <button className="secondary logout-button" onClick={onLogout}><LogOut size={15}/>Log out</button>
            <div className="avatar">VB</div>
          </div>
        </header>
        <div className="content">{children}</div>
      </main>
    </div>
  );
}

function StatCard({ label, value, detail, tone }: { label: string; value: number | string; detail: string; tone: "indigo"|"emerald"|"amber"|"rose" }) {
  return <article className="stat-card"><div className={`stat-icon ${tone}`}><Activity size={17}/></div><div><span>{label}</span><strong>{value}</strong><small>{detail}</small></div></article>;
}

function Overview() {
  const navigate = useNavigate();
  const [stats, setStats] = React.useState<any>(null);
  const [error, setError] = React.useState("");
  React.useEffect(() => {
    api("/dashboard").then(setStats).catch(e => setError(e.message));
  }, []);
  if (error) return <EmptyState title="No workspace session" text={error} action="Create a project" onAction={() => navigate("/projects")} />;
  return <>
    <div className="page-heading">
      <div><span className="eyebrow">Overview</span><h1>Good afternoon</h1><p>Monitor your machine learning workspace.</p></div>
      <button className="primary" onClick={() => navigate("/projects")}><Plus size={16}/>New project</button>
    </div>
    <section className="stats-grid">
      <StatCard label="Projects" value={stats?.total_projects ?? 0} detail={`${stats?.completed_training_jobs ?? 0} completed experiments`} tone="indigo"/>
      <StatCard label="Datasets" value={stats?.uploaded_datasets ?? 0} detail={`${Math.round((stats?.storage_usage ?? 0)/1024)} KB stored`} tone="emerald"/>
      <StatCard label="Experiments" value={stats?.total_experiments ?? 0} detail={`${stats?.active_training_jobs ?? 0} active jobs`} tone="amber"/>
      <StatCard label="Models" value={stats?.trained_models ?? 0} detail={`${stats?.deployed_models ?? 0} deployed`} tone="rose"/>
    </section>
    <section className="grid-two">
      <article className="panel">
        <div className="panel-head"><div><h2>Recent projects</h2><p>Your latest machine learning work</p></div><button className="secondary" onClick={() => navigate("/projects")}>View all</button></div>
        <div className="table-wrap"><table><thead><tr><th>Project</th><th>Problem type</th><th>Updated</th><th>Status</th></tr></thead><tbody>
          {(stats?.recent_projects ?? []).map((p: any) => <tr key={p.id}><td><b>{p.name}</b></td><td>{p.problem_type}</td><td>{new Date(p.updated_at).toLocaleDateString()}</td><td><span className="status">Ready</span></td></tr>)}
          {(!stats?.recent_projects?.length) && <tr><td colSpan={4} className="empty-table">No projects yet. Create one to get started.</td></tr>}
        </tbody></table></div>
      </article>
      <article className="panel quick-actions">
        <div className="panel-head"><div><h2>Quick actions</h2><p>Start a common workflow</p></div></div>
        <button onClick={() => navigate("/projects")}><span><Plus size={17}/></span><div><b>New project</b><small>Configure a training workflow</small></div></button>
        <button onClick={() => navigate("/datasets")}><span><Upload size={17}/></span><div><b>Upload dataset</b><small>Add CSV, XLSX or Parquet data</small></div></button>
        <button onClick={() => navigate("/experiments")}><span><WandSparkles size={17}/></span><div><b>Train models</b><small>Compare real model results</small></div></button>
      </article>
    </section>
  </>;
}

function EmptyState({ title, text, action, onAction }: { title: string; text: string; action: string; onAction: () => void }) {
  return <div className="empty-state"><div className="empty-icon"><Database size={24}/></div><h2>{title}</h2><p>{text}</p><button className="primary" onClick={onAction}>{action}</button></div>;
}

function Projects() {
  const [projects, setProjects] = React.useState<any[]>([]);
  const [name, setName] = React.useState("");
  const [error, setError] = React.useState("");
  const [deletingId, setDeletingId] = React.useState("");
  const load = () => api("/projects").then(setProjects).catch(e => setError(e.message));
  React.useEffect(() => { void load(); }, []);
  async function create(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim()) return;
    await api("/projects", { method: "POST", body: JSON.stringify({ name, description: "" }) });
    setName("");
    load();
  }
  async function removeProject(project: any) {
    const confirmed = window.confirm(
      `Delete "${project.name}" and all its datasets, experiments, trained models, predictions and deployments? This cannot be undone.`
    );
    if (!confirmed) return;
    setDeletingId(project.id);
    setError("");
    try {
      await api(`/projects/${project.id}`, { method: "DELETE" });
      await load();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setDeletingId("");
    }
  }
  return <>
    <div className="page-heading"><div><span className="eyebrow">Workspace</span><h1>Projects</h1><p>Organise datasets, experiments and trained models.</p></div></div>
    {error && <div className="alert">{error}</div>}
    <form className="inline-create" onSubmit={create}><input value={name} onChange={e => setName(e.target.value)} placeholder="New project name" /><button className="primary" type="submit"><Plus size={16}/>Create project</button></form>
    <section className="project-grid">
      {projects.map(p => <article className="project-card" key={p.id}><div className="project-top"><div className="project-icon"><Database size={18}/></div><div className="project-card-actions"><span className="status">{p.problem_type}</span><button className="icon-button danger-icon" title={`Delete ${p.name}`} aria-label={`Delete ${p.name}`} disabled={deletingId === p.id} onClick={() => removeProject(p)}><Trash2 size={15}/></button></div></div><h2>{p.name}</h2><p>{p.description || "No description"}</p><small>Updated {new Date(p.updated_at).toLocaleDateString()}</small></article>)}
      {!projects.length && <EmptyState title="Create your first project" text="Projects keep datasets and experiments together." action="Use the form above" onAction={() => document.querySelector<HTMLInputElement>(".inline-create input")?.focus()} />}
    </section>
  </>;
}

function Datasets() {
  const [projects, setProjects] = React.useState<any[]>([]);
  const [projectId, setProjectId] = React.useState("");
  const [datasets, setDatasets] = React.useState<any[]>([]);
  const [message, setMessage] = React.useState("");
  React.useEffect(() => { api("/projects").then((p) => { setProjects(p); if (p[0]) setProjectId(p[0].id); }).catch(() => {}); }, []);
  React.useEffect(() => { if (projectId) api(`/projects/${projectId}`).then(p => setDatasets(p.datasets ?? [])).catch(() => setDatasets([])); }, [projectId]);
  async function upload(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const input = e.currentTarget.elements.namedItem("file") as HTMLInputElement;
    if (!input.files?.[0] || !projectId) return setMessage("Select a project and file.");
    const form = new FormData();
    form.append("file", input.files[0]);
    try {
      const result = await api(`/datasets?project_id=${encodeURIComponent(projectId)}`, { method: "POST", body: form });
      setMessage(`Imported ${result.name}: ${result.rows} rows, ${result.columns} columns. Quality score ${result.quality.overall}.`);
      api(`/projects/${projectId}`).then(p => setDatasets(p.datasets ?? []));
    } catch (err: any) { setMessage(err.message); }
  }
  return <>
    <div className="page-heading"><div><span className="eyebrow">Data</span><h1>Datasets</h1><p>Upload tabular data, including datasets with text columns.</p></div></div>
    <article className="panel upload-panel">
      <form onSubmit={upload}>
        <label>Project<select value={projectId} onChange={e => setProjectId(e.target.value)}><option value="">Select project</option>{projects.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</select></label>
        <label>Dataset<input name="file" type="file" accept=".csv,.tsv,.xlsx,.json,.jsonl,.parquet" /></label>
        <button className="primary" type="submit"><Upload size={16}/>Upload and profile</button>
      </form>
      {message && <div className="alert">{message}</div>}
    </article>
    <section className="dataset-list">{datasets.map(d => <article className="dataset-row" key={d.id}><div className="project-icon"><Database size={18}/></div><div><b>{d.name}</b><small>{d.rows} rows · {d.columns} columns</small></div></article>)}</section>
  </>;
}

function Experiments() {
  const [projects, setProjects] = React.useState<any[]>([]);
  const [projectId, setProjectId] = React.useState("");
  const [datasets, setDatasets] = React.useState<any[]>([]);
  const [datasetId, setDatasetId] = React.useState("");
  const [target, setTarget] = React.useState("");
  const [columns, setColumns] = React.useState<string[]>([]);
  const [recommendation, setRecommendation] = React.useState<any>(null);
  const [result, setResult] = React.useState<any>(null);
  const [loading, setLoading] = React.useState(false);
  const [downloading, setDownloading] = React.useState(false);
  const [downloadError, setDownloadError] = React.useState("");
  const [forecastHorizon, setForecastHorizon] = React.useState(4);
  React.useEffect(() => { api("/projects").then(p => { setProjects(p); if (p[0]) setProjectId(p[0].id); }).catch(() => {}); }, []);
  React.useEffect(() => { if (projectId) api(`/projects/${projectId}`).then(p => setDatasets(p.datasets ?? [])).catch(() => setDatasets([])); }, [projectId]);
  React.useEffect(() => {
    if (!datasetId) {
      setColumns([]);
      setTarget("");
      setRecommendation(null);
      return;
    }
    setResult(null);
    setRecommendation(null);
    Promise.all([
      api(`/datasets/${datasetId}/preview?limit=1`),
      api(`/datasets/${datasetId}/recommendation`),
    ]).then(([preview, detected]) => {
      setColumns(preview.columns.map((column: any) => column.name));
      setRecommendation(detected);
      setTarget(detected.target || "");
    }).catch((err: any) => {
      setColumns([]);
      setRecommendation({ workflow: "unsupported", explanation: err.message });
    });
  }, [datasetId]);
  async function train(e: React.FormEvent) {
    e.preventDefault();
    setLoading(true);
    setResult(null);
    setDownloadError("");
    const params = new URLSearchParams({ project_id: projectId, dataset_id: datasetId });
    try {
      if (recommendation.workflow === "classification" || recommendation.workflow === "regression") {
        setResult(await api("/experiments", {
          method: "POST",
          body: JSON.stringify({ project_id: projectId, dataset_id: datasetId, target, mode: "balanced", max_models: 8 }),
        }));
      } else if (recommendation.workflow === "time_series") {
        params.set("value_column", recommendation.value_column);
        params.set("horizon", String(forecastHorizon));
        if (recommendation.time_column) params.set("time_column", recommendation.time_column);
        setResult(await api(`/training/time-series?${params.toString()}`, { method: "POST" }));
      } else {
        params.set("algorithm", recommendation.workflow === "anomaly_detection" ? "isolation_forest" : "kmeans");
        setResult(await api(`/training/unsupervised?${params.toString()}`, { method: "POST" }));
      }
    } catch (err: any) {
      setResult({ error: err.message });
    } finally {
      setLoading(false);
    }
  }
  async function downloadUnsupervisedRows() {
    if (!result || !projectId || !datasetId) return;
    setDownloading(true);
    setDownloadError("");
    const params = new URLSearchParams({
      project_id: projectId,
      dataset_id: datasetId,
      algorithm: result.algorithm,
      k: String(result.k ?? 3),
      contamination: String(result.contamination ?? 0.05),
    });
    const isAnomaly = result.problem_type === "anomaly_detection";
    try {
      await downloadCsv(
        `/training/unsupervised/export?${params.toString()}`,
        isAnomaly ? "flagged-anomalies.csv" : "clustered-rows.csv",
      );
    } catch (err: any) {
      setDownloadError(err.message);
    } finally {
      setDownloading(false);
    }
  }
  const leaderboard = result?.leaderboard ?? [];
  const supervised = recommendation?.workflow === "classification" || recommendation?.workflow === "regression";
  const detectedTitle: Record<string, string> = {
    classification: "Classification",
    regression: "Regression",
    clustering: "Clustering",
    anomaly_detection: "Anomaly detection",
    time_series: "Time-series forecasting",
    unsupported: "Cannot detect a supported workflow",
  };
  return <>
    <div className="page-heading"><div><span className="eyebrow">Automatic model selection</span><h1>Experiments</h1><p>Select a dataset; AutoML detects its task and runs the matching analysis.</p></div></div>
    <article className="panel upload-panel"><form onSubmit={train}>
      <label>Project<select value={projectId} onChange={e => setProjectId(e.target.value)}><option value="">Select project</option>{projects.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</select></label>
      <label>Dataset<select value={datasetId} onChange={e => setDatasetId(e.target.value)}><option value="">Select dataset</option>{datasets.map(d => <option key={d.id} value={d.id}>{d.name}</option>)}</select></label>
      {recommendation && <div className="workflow-detection">
        <span className="eyebrow">Automatically detected</span>
        <b>{detectedTitle[recommendation.workflow] || "Analyzing dataset..."}</b>
        <p>{recommendation.explanation}</p>
        {supervised && <label>Detected target<select value={target} onChange={e => setTarget(e.target.value)}>{columns.map(c => <option key={c} value={c}>{c}</option>)}</select></label>}
        {recommendation.workflow === "time_series" && <label>Forecast periods<input type="number" min="1" max="52" value={forecastHorizon} onChange={e => setForecastHorizon(Number(e.target.value))}/></label>}
        <small>Detection confidence: {recommendation.confidence}</small>
      </div>}
      <button className="primary" disabled={loading || !projectId || !datasetId || !recommendation || recommendation.workflow === "unsupported" || (supervised && !target) || (recommendation.workflow === "time_series" && !recommendation.value_column)}>{loading ? "Analyzing..." : "Run detected workflow"}</button>
    </form></article>
    {result?.error && <div className="alert">{result.error}</div>}
    {leaderboard.length > 0 && <article className="panel"><div className="panel-head"><div><h2>Model leaderboard</h2><p>{result.problem_type} · best: {result.best_model}{result.primary_metric === "r2" ? " · R² measures variance explained; it is not accuracy" : ""}</p></div></div><div className="table-wrap"><table><thead><tr><th>Model</th><th>{result.primary_metric}</th><th>Details</th><th>Duration</th></tr></thead><tbody>{leaderboard.map((r: any) => <tr key={r.name}><td><b>{r.name}</b></td><td>{r.primary_score.toFixed(4)}{result.primary_metric === "r2" ? ` (${(r.primary_score * 100).toFixed(1)}%)` : ""}</td><td>{Object.entries(r.metrics).map(([k,v]) => `${k}: ${(v as number).toFixed(3)}`).join(" · ")}</td><td>{r.duration_seconds.toFixed(2)}s</td></tr>)}</tbody></table></div></article>}
    {result && !result.error && !leaderboard.length && <article className="panel discovery-result">
      <div className="panel-head"><div><h2>{result.problem_type === "time_series" ? "Forecast result" : result.problem_type === "clustering" ? "Cluster result" : "Anomaly result"}</h2><p>{result.algorithm || result.value_column} · {result.rows || result.observations} observations</p></div></div>
      <div className="discovery-metrics">
        {result.metrics && Object.entries(result.metrics).map(([key, value]) => <div key={key}><span>{key.replace(/_/g, " ")}</span><b>{typeof value === "number" ? value.toFixed(4) : String(value)}</b></div>)}
        {typeof result.clusters === "number" && <div><span>Clusters found</span><b>{result.clusters}</b></div>}
        {typeof result.flagged_samples === "number" && <div><span>Flagged samples</span><b>{result.flagged_samples}</b></div>}
        {result.forecast && <div className="forecast-values"><span>Forecast</span><b>{result.forecast.map((value: number) => value.toFixed(1)).join(" · ")}</b></div>}
      </div>
      {result.problem_type === "anomaly_detection" && <p className="metric-note">Anomaly scores are not accuracy; no ground-truth labels were supplied.</p>}
      {(result.problem_type === "anomaly_detection" || result.problem_type === "clustering") && <div className="discovery-actions">
        <button className="secondary" type="button" onClick={downloadUnsupervisedRows} disabled={downloading}>{downloading ? "Preparing CSV..." : result.problem_type === "anomaly_detection" ? "Download flagged rows (CSV)" : "Download rows with cluster labels (CSV)"}</button>
        {downloadError && <p className="alert">{downloadError}</p>}
      </div>}
    </article>}
  </>;
}

function Models() {
  const [models, setModels] = React.useState<any[]>([]);
  const [analysisRuns, setAnalysisRuns] = React.useState<any[]>([]);
  const [projects, setProjects] = React.useState<any[]>([]);
  const [datasets, setDatasets] = React.useState<any[]>([]);
  const [projectId, setProjectId] = React.useState("");
  const [datasetId, setDatasetId] = React.useState("");
  const [downloadError, setDownloadError] = React.useState("");
  const [analysisRunsError, setAnalysisRunsError] = React.useState("");
  React.useEffect(() => {
    api("/projects").then((items) => {
      setProjects(items);
      if (items[0]) setProjectId(items[0].id);
    }).catch(() => setProjects([]));
  }, []);
  React.useEffect(() => {
    if (!projectId) {
      setModels([]);
      setAnalysisRuns([]);
      setDatasets([]);
      setDatasetId("");
      return;
    }
    api(`/projects/${projectId}`).then((project) => {
      setDatasets(project.datasets || []);
      setDatasetId("");
    }).catch(() => setDatasets([]));
  }, [projectId]);
  React.useEffect(() => {
    if (!projectId) return;
    const query = new URLSearchParams({ project_id: projectId });
    if (datasetId) query.set("dataset_id", datasetId);
    api(`/models?${query.toString()}`).then(setModels).catch(() => setModels([]));
    setAnalysisRunsError("");
    api(`/analysis-runs?${query.toString()}`)
      .then(setAnalysisRuns)
      .catch((err: any) => {
        setAnalysisRuns([]);
        setAnalysisRunsError(err.message === "Not Found"
          ? "The backend still returns 404 for analysis history. Stop duplicate Uvicorn servers on port 8000, then start one server from the backend folder."
          : `Could not load clustering/anomaly run history: ${err.message}`);
      });
  }, [projectId, datasetId]);
  const comparisons = React.useMemo(() => {
    const grouped = new Map<string, any[]>();
    for (const model of models) {
      if (!grouped.has(model.experiment_id)) grouped.set(model.experiment_id, []);
      grouped.get(model.experiment_id)!.push(model);
    }
    return Array.from(grouped, ([experimentId, candidates]) => ({
      experimentId,
      run: candidates[0],
      candidates: candidates.sort((a, b) => Number(b.is_best) - Number(a.is_best)),
    }));
  }, [models]);
  async function download(modelId: string, modelName: string) {
    setDownloadError("");
    try {
      await downloadModel(modelId, modelName);
    } catch (err: any) {
      setDownloadError(err.message);
    }
  }
  async function downloadAnalysisRows(run: any) {
    setDownloadError("");
    const params = new URLSearchParams({
      project_id: projectId,
      dataset_id: run.dataset.id,
      algorithm: run.algorithm,
      k: String(run.k),
      contamination: String(run.contamination),
    });
    try {
      await downloadCsv(
        `/training/unsupervised/export?${params.toString()}`,
        run.problem_type === "anomaly_detection" ? "flagged-anomalies.csv" : "clustered-rows.csv",
      );
    } catch (err: any) {
      setDownloadError(err.message);
    }
  }
  return <>
    <div className="page-heading"><div><span className="eyebrow">Model selection</span><h1>Compare trained models</h1><p>Choose a project and optionally filter by dataset. Every run is shown, with candidates compared only against their own holdout evaluation.</p></div></div>
    <article className="panel upload-panel">
      <div className="model-filters">
        <label>Project
          <select value={projectId} onChange={e => setProjectId(e.target.value)}>
            <option value="">Select project</option>
            {projects.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
        </label>
        <label>Dataset
          <select value={datasetId} onChange={e => setDatasetId(e.target.value)}>
            <option value="">All datasets in project</option>
            {datasets.map(d => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
        </label>
      </div>
    </article>
    {downloadError && <div className="alert">{downloadError}</div>}
    {analysisRunsError && <div className="alert">{analysisRunsError}</div>}
    {comparisons.map(({ experimentId, run, candidates }) => {
      const bestModel = candidates.find((model: any) => model.is_best);
      const metricNames = Array.from(new Set(candidates.flatMap((model: any) => Object.keys(model.metrics || {}))))
        .filter(metric => metric !== run.primary_metric);
      const otherModels = candidates.filter((model: any) => !model.is_best);
      return <article className="panel model-run-card" key={experimentId}>
        <div className="model-run-title">
          <div><span className="eyebrow">Dataset file</span><h2>{run.dataset?.name || "Dataset"}</h2><p>{run.experiment?.target ? `Target: ${run.experiment.target} · ` : ""}{run.experiment?.problem_type} · {new Date(run.created_at).toLocaleString()}</p></div>
        </div>
        {bestModel && <div className="model-run-best">
          <div><span className="eyebrow">Best model</span><strong>{bestModel.name}</strong><small>{bestModel.primary_metric}: {bestModel.primary_score.toFixed(4)}</small></div>
          <button className="primary" onClick={() => download(bestModel.id, `${bestModel.project?.name || "project"}-${bestModel.dataset?.name || "dataset"}-${bestModel.name}`)}>Download best model</button>
        </div>}
        {otherModels.length > 0 && <details className="other-models">
          <summary>View {otherModels.length} other models</summary>
          <div className="table-wrap"><table><thead><tr><th>Model</th><th>Primary score ({run.primary_metric})</th>{metricNames.map(metric => <th key={metric}>{metric}</th>)}<th>Train time</th><th>Download</th></tr></thead><tbody>
            {otherModels.map((model: any) => <tr key={model.id}>
              <td><b>{model.name}</b><br/><small>{model.algorithm}</small></td>
              <td><b>{model.primary_score.toFixed(4)}</b></td>
              {metricNames.map(metric => <td key={metric}>{typeof model.metrics?.[metric] === "number" ? model.metrics[metric].toFixed(4) : "—"}</td>)}
              <td>{typeof model.duration_seconds === "number" ? `${model.duration_seconds.toFixed(2)}s` : "—"}</td>
              <td><button className="secondary" onClick={() => download(model.id, `${model.project?.name || "project"}-${model.dataset?.name || "dataset"}-${model.name}`)}>Download</button></td>
            </tr>)}
          </tbody></table></div>
        </details>}
        {run.primary_metric === "r2" && <p className="metric-note">R² measures target variance explained; it is not classification accuracy.</p>}
      </article>;
    })}
    {analysisRuns.map((run) => <article className="panel analysis-run-card" key={run.id}>
      <div className="analysis-run-heading">
        <div><span className="eyebrow">{run.problem_type === "anomaly_detection" ? "Anomaly analysis" : "Clustering analysis"}</span><h2>{run.dataset?.name || "Dataset"}</h2><p>{run.algorithm.replace(/_/g, " ")} · {new Date(run.created_at).toLocaleString()}</p></div>
        <button className="secondary" onClick={() => downloadAnalysisRows(run)}>{run.problem_type === "anomaly_detection" ? "Download flagged rows (CSV)" : "Download clustered rows (CSV)"}</button>
      </div>
      <div className="analysis-run-metrics">
        <div><span>Rows analyzed</span><b>{run.rows}</b></div>
        {run.problem_type === "anomaly_detection" ? <div><span>Flagged anomalies</span><b>{run.flagged_samples}</b></div> : <div><span>Clusters found</span><b>{run.clusters}</b></div>}
        {Object.entries(run.metrics || {}).map(([key, value]) => <div key={key}><span>{key.replace(/_/g, " ")}</span><b>{typeof value === "number" ? value.toFixed(4) : String(value)}</b></div>)}
      </div>
      {run.problem_type === "anomaly_detection" && <p className="metric-note">Anomaly scores are not accuracy; no ground-truth labels were supplied.</p>}
    </article>)}
    {!comparisons.length && !analysisRuns.length && !analysisRunsError && <EmptyState title="No completed runs for this selection" text="Train models for this project and dataset to compare their holdout metrics here." action="Open experiments" onAction={() => location.assign("/experiments")} />}
  </>;
}

function SettingsPage() {
  return <><div className="page-heading"><div><span className="eyebrow">Account</span><h1>Settings</h1><p>Local workspace preferences.</p></div></div><article className="panel settings-panel"><h2>Local authentication</h2><p>Accounts and project data are stored in your local database. Configure <code>SECRET_KEY</code> before exposing the service.</p></article></>;
}

function App() {
  const [token, setToken] = React.useState(() => localStorage.getItem("automl_token"));
  const [checkingAuth, setCheckingAuth] = React.useState(Boolean(token));
  const [authMessage, setAuthMessage] = React.useState("");
  const [email, setEmail] = React.useState("demo@example.com");
  const [password, setPassword] = React.useState("password123");
  const [mode, setMode] = React.useState<"login"|"register">("login");
  const [error, setError] = React.useState("");
  const navigate = useNavigate();
  React.useEffect(() => {
    const handleSessionExpired = () => {
      setToken(null);
      setCheckingAuth(false);
      setAuthMessage("Your session expired or became invalid. Please sign in again.");
    };
    window.addEventListener("automl:unauthorized", handleSessionExpired);
    return () => window.removeEventListener("automl:unauthorized", handleSessionExpired);
  }, []);
  React.useEffect(() => {
    if (!token) {
      setCheckingAuth(false);
      return;
    }
    let active = true;
    api("/users/me").catch(() => {}).finally(() => {
      if (active) setCheckingAuth(false);
    });
    return () => { active = false; };
  }, [token]);
  async function auth(e: React.FormEvent) {
    e.preventDefault();
    try {
      const path = mode === "login" ? "/auth/login" : "/auth/register";
      const body = mode === "login" ? { email, password } : { email, password, name: "Demo User" };
      const response = await api(path, { method: "POST", body: JSON.stringify(body) });
      localStorage.setItem("automl_token", response.access_token);
      setAuthMessage("");
      setToken(response.access_token);
      navigate(0);
    } catch (err: any) { setError(err.message); }
  }
  function logout() {
    localStorage.removeItem("automl_token");
    setToken(null);
    setAuthMessage("");
    setError("");
  }
  if (checkingAuth) return <div className="auth-page"><p>Checking your session...</p></div>;
  if (!token) return <div className="auth-page"><div className="auth-card"><div className="brand"><div className="brand-mark"><BrainCircuit size={20}/></div><span>AutoML <b>Studio</b></span></div><h1>{mode === "login" ? "Welcome back" : "Create your workspace"}</h1><p>Build, train and deploy models without writing code.</p>{authMessage && <div className="alert">{authMessage}</div>}<form onSubmit={auth}><label>Email<input type="email" value={email} onChange={e => setEmail(e.target.value)} required/></label><label>Password<input type="password" value={password} onChange={e => setPassword(e.target.value)} required/></label>{error && <div className="alert">{error}</div>}<button className="primary" type="submit">{mode === "login" ? "Sign in" : "Create account"}</button></form><button className="text-button" onClick={() => setMode(mode === "login" ? "register" : "login")}>{mode === "login" ? "Create an account" : "Sign in instead"}</button></div></div>;
  return <Layout onLogout={logout}><Routes><Route path="/" element={<Overview/>}/><Route path="/projects" element={<Projects/>}/><Route path="/datasets" element={<Datasets/>}/><Route path="/experiments" element={<Experiments/>}/><Route path="/models" element={<Models/>}/><Route path="/settings" element={<SettingsPage/>}/></Routes></Layout>;
}

ReactDOM.createRoot(document.getElementById("root")!).render(<React.StrictMode><BrowserRouter><App/></BrowserRouter></React.StrictMode>);
