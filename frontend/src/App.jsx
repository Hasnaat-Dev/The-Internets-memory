import { useEffect, useState } from "react";
import {
  ResponsiveContainer, AreaChart, Area, BarChart, Bar, Cell,
  XAxis, YAxis, CartesianGrid, Tooltip,
} from "recharts";
import {
  Activity, BarChart3, BrainCircuit, Database, FileText, Info,
  LayoutDashboard, Loader2, Menu, Target, TrendingUp, X,
} from "lucide-react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

const initialForm = {
  article_title: "Artificial_intelligence",
  views: 5000,
  baseline_28d: 3000,
  views_avg_3d: 4500,
  views_avg_7d: 4200,
  views_growth_ratio: 1.67,
  day_of_week: 0,
  month: 12,
  hn_stories_24h: 2,
  hn_stories_72h: 5,
};

const fields = [
  { name: "views", label: "Previous day views", step: 1 },
  { name: "baseline_28d", label: "28-day median views", step: "any" },
  { name: "views_avg_3d", label: "3-day average views", step: "any" },
  { name: "views_avg_7d", label: "7-day average views", step: "any" },
  { name: "views_growth_ratio", label: "Views growth ratio", step: "any" },
  { name: "hn_stories_24h", label: "Hacker News stories, 24 h", step: 1 },
  { name: "hn_stories_72h", label: "Hacker News stories, 72 h", step: 1 },
  { name: "day_of_week", label: "Day of week (0–6)", step: 1, max: 6 },
  { name: "month", label: "Month (1–12)", step: 1, min: 1, max: 12 },
];

const navItems = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "analytics", label: "Attention Analytics", icon: BarChart3 },
  { id: "prediction", label: "Spike Prediction", icon: Target },
  { id: "about", label: "About the Project", icon: Info },
];

const statCards = [
  { key: "total_articles", label: "Total Articles", icon: FileText, tone: "indigo" },
  { key: "total_records", label: "Historical Records", icon: Database, tone: "slate" },
  { key: "spike_cases", label: "Spike Events", icon: TrendingUp, tone: "amber" },
  { key: "normal_cases", label: "Normal Cases", icon: Activity, tone: "green" },
];

const methodology = [
  ["Data Collection", "Wikipedia daily pageviews and Hacker News story activity."],
  ["Feature Engineering", "Rolling averages, a 28-day median, growth ratio and calendar fields."],
  ["Machine Learning", "A Random Forest classifier separates spike cases from normal ones."],
  ["Prediction Horizon", "Estimates whether a spike is likely within the next 7 days."],
];

const formatArticle = (value = "") => String(value).replaceAll("_", " ");
const formatNumber = (value) => (value == null ? "—" : Number(value).toLocaleString());
const compact = (value) =>
  Intl.NumberFormat("en", { notation: "compact" }).format(value);
const shorten = (value) => {
  const name = formatArticle(value);
  return name.length > 18 ? `${name.slice(0, 17)}…` : name;
};

// Display bands chosen for the UI. They are not a model output.
const getRisk = (probability) => {
  if (probability >= 70) return { level: "high", label: "High risk" };
  if (probability >= 40) return { level: "medium", label: "Moderate risk" };
  return { level: "low", label: "Low risk" };
};

async function getJson(path, signal) {
  const response = await fetch(`${API_URL}${path}`, { signal });
  if (!response.ok) throw new Error(`Request to ${path} failed.`);
  return response.json();
}

function ChartTooltip({ active, payload, label, unit }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip">
      <span>{formatArticle(label)}</span>
      <strong>{formatNumber(payload[0].value)} {unit}</strong>
    </div>
  );
}

function ChartCard({ title, note, hasData, loading, children }) {
  return (
    <article className="card">
      <h3>{title}</h3>
      <p className="muted">{note}</p>
      <div className="chart-area">
        {hasData ? (
          <ResponsiveContainer width="100%" height="100%">{children}</ResponsiveContainer>
        ) : (
          <div className="empty-state" role="status">
            {loading ? <Loader2 className="spin" size={20} /> : <Database size={20} />}
            {loading ? "Loading analytics…" : "No data. Check that the API is running, then reload."}
          </div>
        )}
      </div>
    </article>
  );
}

function App() {
  const [articles, setArticles] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [dataLoading, setDataLoading] = useState(true);
  const [apiStatus, setApiStatus] = useState("checking");
  const [form, setForm] = useState(initialForm);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeSection, setActiveSection] = useState("overview");
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;

    const loadDashboard = async () => {
      const [health, articleData, analyticsData] = await Promise.allSettled([
        getJson("/health", signal),
        getJson("/articles", signal),
        getJson("/analytics", signal),
      ]);
      if (signal.aborted) return;

      setApiStatus(health.status === "fulfilled" ? "connected" : "offline");

      if (articleData.status === "fulfilled") {
        const list = articleData.value.articles || [];
        setArticles(list);
        if (list.length) {
          setForm((previous) =>
            list.includes(previous.article_title)
              ? previous
              : { ...previous, article_title: list[0] }
          );
        }
      }
      if (analyticsData.status === "fulfilled") setAnalytics(analyticsData.value);
      setDataLoading(false);
    };

    loadDashboard();
    return () => controller.abort();
  }, []);

  const handleChange = (event) => {
    const { name, value } = event.target;
    setForm((previous) => ({ ...previous, [name]: value }));
    setResult(null);
    setError("");
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    const payload = { ...form };
    fields.forEach(({ name }) => {
      payload[name] = Number(form[name]);
    });

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string" ? data.detail : "The API rejected the request. Check the input values."
        );
      }
      setResult(data);
    } catch (err) {
      setError(
        err instanceof TypeError ? "Cannot reach the API. Start FastAPI and try again." : err.message
      );
    } finally {
      setLoading(false);
    }
  };

  const goTo = (id) => {
    setActiveSection(id);
    setMenuOpen(false);
  };

  const statusText = {
    checking: "Checking backend",
    connected: "Backend connected",
    offline: "Backend offline",
  }[apiStatus];

  const dailyViews = analytics?.daily_views ?? [];
  const articleSpikes = analytics?.article_spikes ?? [];
  const activeLabel = navItems.find((item) => item.id === activeSection).label;
  const probability = Number(result?.spike_probability);
  const hasProbability = result?.spike_probability != null && Number.isFinite(probability);
  const risk = hasProbability ? getRisk(probability) : null;
  const rankedSpikes = [...articleSpikes].sort((a, b) => b.spikes - a.spikes);
  const labelled = Number(analytics?.spike_cases) + Number(analytics?.normal_cases);
  const share = (key) =>
    labelled > 0 && analytics?.[key] != null
      ? `${((analytics[key] / labelled) * 100).toFixed(1)}% of labelled cases`
      : null;
  const notes = {
    total_articles: "Wikipedia topics tracked",
    total_records: "Daily pageview history",
    spike_cases: share("spike_cases") ?? "Labelled spike events",
    normal_cases: share("normal_cases") ?? "Labelled normal events",
  };

  return (
    <div className="app">
      <aside className={`sidebar ${menuOpen ? "open" : ""}`}>
        <div className="brand-row">
          <div className="brand">
            <span className="brand-icon"><BrainCircuit size={20} /></span>
            <span>
              <strong>The Internet's Memory</strong>
              <small>Attention intelligence</small>
            </span>
          </div>
          <button
            type="button"
            className="menu-button"
            onClick={() => setMenuOpen(!menuOpen)}
            aria-label="Toggle navigation"
            aria-expanded={menuOpen}
          >
            {menuOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
        <nav aria-label="Workspace">
          <p className="nav-title">Workspace</p>
          {navItems.map(({ id, label, icon: Icon }) => (
            <a
              key={id}
              href={`#${id}`}
              className={`nav-item ${activeSection === id ? "active" : ""}`}
              onClick={() => goTo(id)}
            >
              <Icon size={17} /> {label}
            </a>
          ))}
        </nav>
        <div className="sidebar-status">
          <span className={`dot ${apiStatus}`} /> {statusText}
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span> / <strong>{activeLabel}</strong>
          </div>
          <div className="topbar-right">
            <span className="project-label">CS4135 · Data Science</span>
            <span className="pill">
              <span className={`dot ${apiStatus}`} />
              {apiStatus === "connected" ? "Model service online" : apiStatus === "offline" ? "Model unavailable" : "Checking model"}
            </span>
          </div>
        </header>

        <main className="content">
          <section id="overview">
            <div className="hero">
              <div>
                <h1>Online Attention Intelligence</h1>
                <p>Monitor historical attention patterns and predict emerging Wikipedia attention spikes.</p>
                <a className="hero-button" href="#prediction" onClick={() => goTo("prediction")}>
                  <Target size={16} /> Run a prediction
                </a>
              </div>
              <div className="trace">
                <div className="trace-plot">
                  {dailyViews.length > 0 && (
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={dailyViews.slice(-90)}>
                        <Area type="monotone" dataKey="views" stroke="#a9b6ff" strokeWidth={2} fill="#6675e8" fillOpacity={0.22} />
                      </AreaChart>
                    </ResponsiveContainer>
                  )}
                </div>
                <div className="horizon"><strong>7</strong>day prediction horizon</div>
                <p className="trace-note">
                  {dailyViews.length > 0 ? `Recorded pageviews, last ${Math.min(90, dailyViews.length)} days` : "Waiting for pageview history"}
                </p>
              </div>
            </div>
            <div className="stats">
              {statCards.map(({ key, label, icon: Icon, tone }) => (
                <article className={`card stat ${tone}`} key={key}>
                  <span className={`stat-icon ${tone}`}><Icon size={17} /></span>
                  <p className="muted">{label}</p>
                  <strong>{formatNumber(analytics?.[key])}</strong>
                  <small>{notes[key]}</small>
                </article>
              ))}
            </div>
          </section>

          <section id="analytics">
            <h2>Attention analytics</h2>
            <div className="charts">
              <ChartCard
                title="Daily Wikipedia Pageviews"
                note={dailyViews.length ? `${dailyViews.length} days of history` : "Historical trend"}
                hasData={dailyViews.length > 0}
                loading={dataLoading}
              >
                <AreaChart data={dailyViews} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                  <defs>
                    <linearGradient id="viewsFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#4f5fd5" stopOpacity={0.28} />
                      <stop offset="100%" stopColor="#4f5fd5" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid vertical={false} stroke="#e9ecf3" />
                  <XAxis dataKey="date" tickFormatter={(value) => String(value).slice(5, 10)} minTickGap={32} tickLine={false} axisLine={false} />
                  <YAxis tickFormatter={compact} width={48} tickLine={false} axisLine={false} />
                  <Tooltip content={<ChartTooltip unit="views" />} />
                  <Area type="monotone" dataKey="views" stroke="#4f5fd5" strokeWidth={2.2} fill="url(#viewsFill)" activeDot={{ r: 5 }} />
                </AreaChart>
              </ChartCard>
              <ChartCard
                title="Article Attention Spike Analysis"
                note="Ranked from most to fewest recorded spikes. Hover for the full name."
                hasData={articleSpikes.length > 0}
                loading={dataLoading}
              >
                <BarChart data={rankedSpikes} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                  <CartesianGrid vertical={false} stroke="#edf0f4" />
                  <XAxis dataKey="article" tickFormatter={shorten} angle={-45} textAnchor="end" interval={0} height={105} tickLine={false} axisLine={false} />
                  <YAxis allowDecimals={false} width={48} tickLine={false} axisLine={false} />
                  <Tooltip cursor={{ fill: "#eef0fa" }} content={<ChartTooltip unit="spikes" />} />
                  <Bar dataKey="spikes" radius={[6, 6, 0, 0]} maxBarSize={28}>
                    {rankedSpikes.map((item) => (
                      <Cell key={item.article} fill={item.spikes === rankedSpikes[0].spikes ? "#27337f" : "#8693e6"} />
                    ))}
                  </Bar>
                </BarChart>
              </ChartCard>
            </div>
          </section>

          <section id="prediction">
            <h2>Spike prediction</h2>
            <div className="prediction">
              <form className="card" onSubmit={handleSubmit}>
                <label className="field">
                  Wikipedia article
                  <select name="article_title" value={form.article_title} onChange={handleChange} required>
                    {(articles.length ? articles : [form.article_title]).map((article) => (
                      <option key={article} value={article}>{formatArticle(article)}</option>
                    ))}
                  </select>
                </label>
                <p className="muted hint">Enter the measurements for this article. They do not fill in automatically.</p>
                <div className="inputs">
                  {fields.map(({ name, label, step, min = 0, max }) => (
                    <label className="field" key={name}>
                      {label}
                      <input type="number" inputMode="decimal" name={name} value={form[name]} step={step} min={min} max={max} onChange={handleChange} required />
                    </label>
                  ))}
                </div>
                <button type="submit" className="primary" disabled={loading || apiStatus !== "connected"}>
                  {loading && <Loader2 className="spin" size={16} />}
                  {loading ? "Generating…" : "Generate prediction"}
                </button>
                {error && <p className="error" role="alert">{error}</p>}
              </form>

              <aside className="card result" aria-live="polite">
                <h3>Prediction result</h3>
                {result ? (
                  <>
                    <p className="muted">{formatArticle(result.article_title)}</p>
                    <span className="badge">{result.result}</span>
                    {hasProbability ? (
                      <>
                        <div className={`ring ${risk.level}`} style={{ "--value": Math.min(100, Math.max(0, probability)) }}>
                          <div><strong>{result.spike_probability}%</strong><span>spike probability</span></div>
                        </div>
                        <span className={`risk ${risk.level}`}>{risk.label}</span>
                      </>
                    ) : (
                      <p className="muted">The model did not return a probability.</p>
                    )}
                    <p className="muted small">Risk bands: low below 40%, moderate 40% to below 70%, high 70% and above.</p>
                  </>
                ) : (
                  <div className="empty-state">
                    <Target size={22} />
                    {loading ? "Running the model…" : "Generate a prediction to see the result here."}
                  </div>
                )}
              </aside>
            </div>
          </section>

          <section id="about">
            <h2>Methodology</h2>
            <ol className="method">
              {methodology.map(([title, text], index) => (
                <li className="card" key={title}>
                  <span>{index + 1}</span>
                  <h3>{title}</h3>
                  <p className="muted">{text}</p>
                </li>
              ))}
            </ol>
          </section>
        </main>

        <footer className="footer">
          <strong>The Internet's Memory</strong>
          <span>Academic Data Science Project · CS4135</span>
        </footer>
      </div>
    </div>
  );
}

export default App;