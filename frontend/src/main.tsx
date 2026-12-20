import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes, useNavigate } from "react-router-dom";
import {
  Activity, BarChart3, BrainCircuit, Database, LayoutDashboard, Moon, Plus,
  Rocket, Settings, Sun, Upload, WandSparkles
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
          <NavLink to="/deployments"><Rocket size={18}/>Deployments</NavLink>
          <NavLink to="/monitoring"><Activity size={18}/>Monitoring</NavLink>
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
  const load = () => api("/projects").then(setProjects).catch(e => setError(e.message));
  React.useEffect(() => { void load(); }, []);
  async function create(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim()) return;
    await api("/projects", { method: "POST", body: JSON.stringify({ name, description: "" }) });
    setName("");
    load();
  }
  return <>
    <div className="page-heading"><div><span className="eyebrow">Workspace</span><h1>Projects</h1><p>Organise datasets, experiments and deployments.</p></div></div>
    {error && <div className="alert">{error}</div>}
    <form className="inline-create" onSubmit={create}><input value={name} onChange={e => setName(e.target.value)} placeholder="New project name" /><button className="primary" type="submit"><Plus size={16}/>Create project</button></form>
    <section className="project-grid">
      {projects.map(p => <article className="project-card" key={p.id}><div className="project-top"><div className="project-icon"><Database size={18}/></div><span className="status">{p.problem_type}</span></div><h2>{p.name}</h2><p>{p.description || "No description"}</p><small>Updated {new Date(p.updated_at).toLocaleDateString()}</small></article>)}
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
    try { setResult(await api("/experiments", { method: "POST", body: JSON.stringify({ project_id: projectId, dataset_id: datasetId, target, mode: "balanced", max_models: 5 }) })); }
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
    {leaderboard.length > 0 && <article className="panel"><div className="panel-head"><div><h2>Model leaderboard</h2><p>{result.problem_type} · best: {result.best_model}</p></div></div><div className="table-wrap"><table><thead><tr><th>Model</th><th>{result.primary_metric}</th><th>Details</th><th>Duration</th></tr></thead><tbody>{leaderboard.map((r: any) => <tr key={r.name}><td><b>{r.name}</b></td><td>{r.primary_score.toFixed(4)}</td><td>{Object.entries(r.metrics).map(([k,v]) => `${k}: ${(v as number).toFixed(3)}`).join(" · ")}</td><td>{r.duration_seconds.toFixed(2)}s</td></tr>)}</tbody></table></div></article>}
  </>;
}

function Models() {
  const [models, setModels] = React.useState<any[]>([]);
  React.useEffect(() => { api("/models").then(setModels).catch(() => setModels([])); }, []);
  async function deploy(modelId: string) {
    const name = window.prompt("Deployment name", "Local API");
    if (name) await api(`/deployments?model_id=${encodeURIComponent(modelId)}&name=${encodeURIComponent(name)}`, { method: "POST" });
  }
  return <>
    <div className="page-heading"><div><span className="eyebrow">Registry</span><h1>Models</h1><p>Export and deploy completed model artefacts.</p></div></div>
    {models.length ? <article className="panel"><div className="table-wrap"><table><thead><tr><th>Model</th><th>Algorithm</th><th>Metric</th><th>Score</th><th>Stage</th><th></th></tr></thead><tbody>{models.map(m => <tr key={m.id}><td><b>{m.name}</b></td><td>{m.algorithm}</td><td>{m.primary_metric}</td><td>{m.primary_score.toFixed(4)}</td><td><span className="status">{m.stage}</span></td><td><button className="secondary" onClick={() => deploy(m.id)}>Deploy</button></td></tr>)}</tbody></table></div></article> :
      <EmptyState title="Run an experiment" text="Completed models will appear here with real validation metrics." action="Open experiments" onAction={() => location.assign("/experiments")} />}
  </>;
}

function Deployments() {
  const [deployments, setDeployments] = React.useState<any[]>([]);
  const load = () => api("/deployments").then(setDeployments).catch(() => setDeployments([]));
  React.useEffect(() => { void load(); }, []);
  return <>
    <div className="page-heading"><div><span className="eyebrow">MLOps</span><h1>Deployments</h1><p>Manage local prediction endpoints and monitoring.</p></div></div>
    {deployments.length ? <section className="dataset-list">{deployments.map(d => <article className="dataset-row" key={d.id}><div className="project-icon"><Rocket size={18}/></div><div><b>{d.name}</b><small>{d.active ? "Active" : "Inactive"} · {d.id}</small></div></article>)}</section> :
      <EmptyState title="No active deployments" text="Train a model, register it, and create a secured local API." action="Open models" onAction={() => location.assign("/models")} />}
  </>;
}

function SettingsPage() {
  return <><div className="page-heading"><div><span className="eyebrow">Account</span><h1>Settings</h1><p>Local workspace preferences.</p></div></div><article className="panel settings-panel"><h2>Local authentication</h2><p>Accounts and project data are stored in your local database. Configure <code>SECRET_KEY</code> before exposing the service.</p></article></>;
}

function Monitoring() {
  const [predictions, setPredictions] = React.useState<any[]>([]);
  const [deployments, setDeployments] = React.useState<any[]>([]);
  React.useEffect(() => {
    api("/predictions").then(setPredictions).catch(() => setPredictions([]));
    api("/deployments").then(setDeployments).catch(() => setDeployments([]));
  }, []);
  const averageLatency = predictions.length
    ? predictions.reduce((sum, item) => sum + item.latency_ms, 0) / predictions.length
    : 0;
  return <>
    <div className="page-heading"><div><span className="eyebrow">MLOps</span><h1>Monitoring</h1><p>Live local prediction and deployment statistics.</p></div></div>
    <section className="stats-grid">
      <StatCard label="Predictions" value={predictions.length} detail="Recent prediction requests" tone="indigo"/>
      <StatCard label="Active deployments" value={deployments.filter(d => d.active).length} detail="Secured local endpoints" tone="emerald"/>
      <StatCard label="Average latency" value={`${averageLatency.toFixed(1)} ms`} detail="Across recent predictions" tone="amber"/>
      <StatCard label="Deployments" value={deployments.length} detail="All registered endpoints" tone="rose"/>
    </section>
    <article className="panel"><div className="panel-head"><div><h2>Recent predictions</h2><p>Sensitive input values remain in the local database</p></div></div>
      {predictions.length ? <div className="table-wrap"><table><thead><tr><th>Model</th><th>Prediction</th><th>Latency</th><th>Time</th></tr></thead><tbody>{predictions.map(p => <tr key={p.id}><td>{p.model_id.slice(0,8)}</td><td><code>{JSON.stringify(p.output)}</code></td><td>{p.latency_ms.toFixed(2)} ms</td><td>{new Date(p.created_at).toLocaleString()}</td></tr>)}</tbody></table></div> :
        <div className="empty-table">No predictions recorded yet.</div>}
    </article>
  </>;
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
  return <Layout><Routes><Route path="/" element={<Overview/>}/><Route path="/projects" element={<Projects/>}/><Route path="/datasets" element={<Datasets/>}/><Route path="/experiments" element={<Experiments/>}/><Route path="/models" element={<Models/>}/><Route path="/deployments" element={<Deployments/>}/><Route path="/monitoring" element={<Monitoring/>}/><Route path="/settings" element={<SettingsPage/>}/></Routes></Layout>;
}

ReactDOM.createRoot(document.getElementById("root")!).render(<React.StrictMode><BrowserRouter><App/></BrowserRouter></React.StrictMode>);
