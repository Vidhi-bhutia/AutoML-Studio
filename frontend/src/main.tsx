import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes, useNavigate } from "react-router-dom";
import {
  Activity, BarChart3, BrainCircuit, Database, LayoutDashboard, Moon, Plus,
  Settings, Sun, Trash2, Upload, WandSparkles
} from "lucide-react";
import "./styles.css";

const API = "/api";

async function api(path: string, options: RequestInit = {}) {
  const token = localStorage.getItem("automl_token");
  const headers = new Headers(options.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (options.body && !(options.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const response = await fetch(`${API}${path}`, { ...options, headers });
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

function IconButton({ children, label, onClick }: { children: React.ReactNode; label: string; onClick?: () => void }) {
  return <button className="icon-button" title={label} aria-label={label} onClick={onClick}>{children}</button>;
}

function Layout({ children }: { children: React.ReactNode }) {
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
    <div className="page-heading"><div><span className="eyebrow">Data</span><h1>Datasets</h1><p>Upload and profile structured data.</p></div></div>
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
  const [result, setResult] = React.useState<any>(null);
  const [loading, setLoading] = React.useState(false);
  React.useEffect(() => { api("/projects").then(p => { setProjects(p); if (p[0]) setProjectId(p[0].id); }).catch(() => {}); }, []);
  React.useEffect(() => { if (projectId) api(`/projects/${projectId}`).then(p => setDatasets(p.datasets ?? [])).catch(() => setDatasets([])); }, [projectId]);
  React.useEffect(() => { if (datasetId) api(`/datasets/${datasetId}/preview?limit=1`).then(p => setColumns(p.columns.map((c: any) => c.name))).catch(() => setColumns([])); }, [datasetId]);
  async function train(e: React.FormEvent) {
    e.preventDefault();
    setLoading(true); setResult(null);
    try { setResult(await api("/experiments", { method: "POST", body: JSON.stringify({ project_id: projectId, dataset_id: datasetId, target, mode: "balanced", max_models: 8 }) })); }
    catch (err: any) { setResult({ error: err.message }); }
    finally { setLoading(false); }
  }
  const leaderboard = result?.leaderboard ?? [];
  return <>
    <div className="page-heading"><div><span className="eyebrow">Training</span><h1>Experiments</h1><p>Train and compare real machine learning models.</p></div></div>
    <article className="panel upload-panel"><form onSubmit={train}>
      <label>Project<select value={projectId} onChange={e => setProjectId(e.target.value)}><option value="">Select project</option>{projects.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}</select></label>
      <label>Dataset<select value={datasetId} onChange={e => setDatasetId(e.target.value)}><option value="">Select dataset</option>{datasets.map(d => <option key={d.id} value={d.id}>{d.name}</option>)}</select></label>
      <label>Target<select value={target} onChange={e => setTarget(e.target.value)}><option value="">Select target</option>{columns.map(c => <option key={c} value={c}>{c}</option>)}</select></label>
      <button className="primary" disabled={loading || !projectId || !datasetId || !target}>{loading ? "Training..." : "Start training"}</button>
    </form></article>
    {result?.error && <div className="alert">{result.error}</div>}
    {leaderboard.length > 0 && <article className="panel"><div className="panel-head"><div><h2>Model leaderboard</h2><p>{result.problem_type} · best: {result.best_model}{result.primary_metric === "r2" ? " · R² measures variance explained; it is not accuracy" : ""}</p></div></div><div className="table-wrap"><table><thead><tr><th>Model</th><th>{result.primary_metric}</th><th>Details</th><th>Duration</th></tr></thead><tbody>{leaderboard.map((r: any) => <tr key={r.name}><td><b>{r.name}</b></td><td>{r.primary_score.toFixed(4)}{result.primary_metric === "r2" ? ` (${(r.primary_score * 100).toFixed(1)}%)` : ""}</td><td>{Object.entries(r.metrics).map(([k,v]) => `${k}: ${(v as number).toFixed(3)}`).join(" · ")}</td><td>{r.duration_seconds.toFixed(2)}s</td></tr>)}</tbody></table></div></article>}
  </>;
}

function Models() {
  const [models, setModels] = React.useState<any[]>([]);
  const [projects, setProjects] = React.useState<any[]>([]);
  const [datasets, setDatasets] = React.useState<any[]>([]);
  const [projectId, setProjectId] = React.useState("");
  const [datasetId, setDatasetId] = React.useState("");
  const [experimentId, setExperimentId] = React.useState("");
  const [downloadError, setDownloadError] = React.useState("");
  React.useEffect(() => {
    api("/projects").then((items) => {
      setProjects(items);
      if (items[0]) setProjectId(items[0].id);
    }).catch(() => setProjects([]));
  }, []);
  React.useEffect(() => {
    if (!projectId) {
      setModels([]);
      setDatasets([]);
      setDatasetId("");
      setExperimentId("");
      return;
    }
    api(`/projects/${projectId}`).then((project) => {
      setDatasets(project.datasets || []);
      setDatasetId("");
      setExperimentId("");
    }).catch(() => setDatasets([]));
  }, [projectId]);
  React.useEffect(() => {
    if (!projectId) return;
    const query = new URLSearchParams({ project_id: projectId });
    if (datasetId) query.set("dataset_id", datasetId);
    api(`/models?${query.toString()}`).then(setModels).catch(() => setModels([]));
  }, [projectId, datasetId]);
  const experiments = React.useMemo(() => {
    const unique = new Map<string, any>();
    for (const model of models) {
      if (!unique.has(model.experiment_id)) unique.set(model.experiment_id, model);
    }
    return Array.from(unique.values());
  }, [models]);
  React.useEffect(() => {
    if (!experiments.some((experiment) => experiment.experiment_id === experimentId)) {
      setExperimentId(experiments[0]?.experiment_id || "");
    }
  }, [experiments, experimentId]);
  const comparison = models
    .filter((model) => model.experiment_id === experimentId)
    .sort((a, b) => Number(b.is_best) - Number(a.is_best));
  const bestModel = comparison.find((model) => model.is_best);
  const metricNames = Array.from(new Set(comparison.flatMap((model) => Object.keys(model.metrics || {}))));
  async function download(modelId: string, modelName: string) {
    setDownloadError("");
    try {
      await downloadModel(modelId, modelName);
    } catch (err: any) {
      setDownloadError(err.message);
    }
  }
  return <>
    <div className="page-heading"><div><span className="eyebrow">Model selection</span><h1>Compare trained models</h1><p>Choose a project, dataset and training run to compare candidates on the same holdout evaluation.</p></div></div>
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
        <label>Training run
          <select value={experimentId} onChange={e => setExperimentId(e.target.value)} disabled={!experiments.length}>
            {!experiments.length && <option value="">No completed training runs</option>}
            {experiments.map((experiment) => (
              <option key={experiment.experiment_id} value={experiment.experiment_id}>
                {experiment.dataset?.name || "Dataset"} · {experiment.experiment?.target || "No target"} · {new Date(experiment.created_at).toLocaleString()}
              </option>
            ))}
          </select>
        </label>
      </div>
    </article>
    {downloadError && <div className="alert">{downloadError}</div>}
    {bestModel && <article className="best-model-card">
      <div className="best-model-copy"><span className="eyebrow">Recommended model · best holdout score</span><h2>{bestModel.name}</h2><p>{bestModel.project?.name} / {bestModel.dataset?.name} · target: {bestModel.experiment?.target} · {bestModel.experiment?.problem_type}</p></div>
      <div className="best-model-score"><span>{bestModel.primary_metric}</span><strong>{bestModel.primary_score.toFixed(4)}</strong></div>
      <button className="primary" onClick={() => download(bestModel.id, `${bestModel.project?.name || "project"}-${bestModel.dataset?.name || "dataset"}-${bestModel.name}`)}>Download best model</button>
    </article>}
    {comparison.length ? <article className="panel comparison-panel">
      <div className="panel-head"><div><h2>Candidate comparison</h2><p>{comparison.length} models · {comparison[0].experiment?.problem_type} · same training run and holdout split</p></div></div>
      <div className="table-wrap"><table><thead><tr><th>Rank</th><th>Model</th><th>Primary score ({comparison[0].primary_metric})</th>{metricNames.map(metric => <th key={metric}>{metric}</th>)}<th>Train time</th></tr></thead><tbody>
        {comparison.map((model, index) => <tr key={model.id} className={model.is_best ? "best-model-row" : ""}>
          <td>{model.is_best ? <span className="best-badge">BEST</span> : index + 1}</td>
          <td><b>{model.name}</b><br/><small>{model.algorithm}</small></td>
          <td><b>{model.primary_score.toFixed(4)}</b></td>
          {metricNames.map(metric => <td key={metric}>{typeof model.metrics?.[metric] === "number" ? model.metrics[metric].toFixed(4) : "—"}</td>)}
          <td>{typeof model.duration_seconds === "number" ? `${model.duration_seconds.toFixed(2)}s` : "—"}</td>
        </tr>)}
      </tbody></table></div>
      {comparison[0].primary_metric === "r2" && <p className="metric-note">R² is the share of target variance explained by the model; it is not classification accuracy. Higher is better, with 1.0 indicating a perfect fit.</p>}
    </article> : <EmptyState title="No completed runs for this selection" text="Train models for this project and dataset to compare their holdout metrics here." action="Open experiments" onAction={() => location.assign("/experiments")} />}
  </>;
}

function SettingsPage() {
  return <><div className="page-heading"><div><span className="eyebrow">Account</span><h1>Settings</h1><p>Local workspace preferences.</p></div></div><article className="panel settings-panel"><h2>Local authentication</h2><p>Accounts and project data are stored in your local database. Configure <code>SECRET_KEY</code> before exposing the service.</p></article></>;
}

function App() {
  const token = localStorage.getItem("automl_token");
  const [email, setEmail] = React.useState("demo@example.com");
  const [password, setPassword] = React.useState("password123");
  const [mode, setMode] = React.useState<"login"|"register">("login");
  const [error, setError] = React.useState("");
  const navigate = useNavigate();
  async function auth(e: React.FormEvent) {
    e.preventDefault();
    try {
      const path = mode === "login" ? "/auth/login" : "/auth/register";
      const body = mode === "login" ? { email, password } : { email, password, name: "Demo User" };
      const response = await api(path, { method: "POST", body: JSON.stringify(body) });
      localStorage.setItem("automl_token", response.access_token);
      navigate(0);
    } catch (err: any) { setError(err.message); }
  }
  if (!token) return <div className="auth-page"><div className="auth-card"><div className="brand"><div className="brand-mark"><BrainCircuit size={20}/></div><span>AutoML <b>Studio</b></span></div><h1>{mode === "login" ? "Welcome back" : "Create your workspace"}</h1><p>Build, train and deploy models without writing code.</p><form onSubmit={auth}><label>Email<input type="email" value={email} onChange={e => setEmail(e.target.value)} required/></label><label>Password<input type="password" value={password} onChange={e => setPassword(e.target.value)} required/></label>{error && <div className="alert">{error}</div>}<button className="primary" type="submit">{mode === "login" ? "Sign in" : "Create account"}</button></form><button className="text-button" onClick={() => setMode(mode === "login" ? "register" : "login")}>{mode === "login" ? "Create an account" : "Sign in instead"}</button></div></div>;
  return <Layout><Routes><Route path="/" element={<Overview/>}/><Route path="/projects" element={<Projects/>}/><Route path="/datasets" element={<Datasets/>}/><Route path="/experiments" element={<Experiments/>}/><Route path="/models" element={<Models/>}/><Route path="/settings" element={<SettingsPage/>}/></Routes></Layout>;
}

ReactDOM.createRoot(document.getElementById("root")!).render(<React.StrictMode><BrowserRouter><App/></BrowserRouter></React.StrictMode>);
