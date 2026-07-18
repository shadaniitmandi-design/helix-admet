import {
  Activity,
  AlertTriangle,
  ArrowDown,
  ArrowRight,
  Atom,
  Beaker,
  Brain,
  CheckCircle2,
  Cpu,
  Database,
  FlaskConical,
  Gauge,
  Loader2,
  Pill,
  ShieldAlert
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { fetchExamples, fetchMetrics, predictAdmet } from "./api";

const DEFAULT_SMILES = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C";

const LOCAL_EXAMPLES = [
  { name: "Aspirin", smiles: "CC(=O)OC1=CC=CC=C1C(=O)O" },
  { name: "Caffeine", smiles: DEFAULT_SMILES },
  { name: "Ibuprofen", smiles: "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O" },
  { name: "Paracetamol", smiles: "CC(=O)NC1=CC=C(O)C=C1" },
  { name: "Warfarin", smiles: "CC(=O)CC(C1=CC=CC=C1)C2=C(O)c3ccccc3OC2=O" }
];

const CATEGORY_ICONS = {
  Absorption: Beaker,
  Distribution: Brain,
  Metabolism: Cpu
};

function App() {
  const [smiles, setSmiles] = useState(DEFAULT_SMILES);
  const [examples, setExamples] = useState(LOCAL_EXAMPLES);
  const [metrics, setMetrics] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let mounted = true;

    fetchExamples()
      .then((payload) => {
        if (mounted && payload.examples?.length) setExamples(payload.examples);
      })
      .catch(() => {});

    fetchMetrics()
      .then((payload) => {
        if (mounted) setMetrics(payload);
      })
      .catch(() => {});

    predictAdmet(DEFAULT_SMILES)
      .then((payload) => {
        if (mounted) {
          setPrediction(payload);
          setError("");
        }
      })
      .catch((err) => {
        if (mounted) setError(err.message);
      })
      .finally(() => {
        if (mounted) setLoading(false);
      });

    return () => {
      mounted = false;
    };
  }, []);

  async function runPrediction(nextSmiles = smiles) {
    const cleaned = nextSmiles.trim();
    if (!cleaned) {
      setError("Enter a SMILES string first.");
      return;
    }

    setLoading(true);
    setError("");
    try {
      const payload = await predictAdmet(cleaned);
      setPrediction(payload);
      setSmiles(cleaned);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const status = prediction?.model_status || metrics?.model_status;

  return (
    <div className="app">
      <div className="grain" aria-hidden="true" />
      <Header />

      <main>
        <section className="hero" id="predict">
          <div className="hero-copy">
            <div className="eyebrow">
              <span />
              ADMET intelligence engine
            </div>
            <h1>
              Decode molecular destiny <em>in one string</em>
            </h1>
            <p>
              Paste a SMILES string and get five model-backed ADMET endpoints:
              intestinal absorption, BBB penetration, CYP2D6 inhibition,
              solubility, and steady-state distribution.
            </p>
            <div className="hero-actions">
              <a className="acid-button" href="#console">
                <ArrowDown size={16} />
                Run prediction
              </a>
              <a className="ghost-button" href="#metrics">
                <Gauge size={16} />
                Test metrics
              </a>
            </div>
          </div>

          <div className="hero-console" id="console">
            <Predictor
              smiles={smiles}
              setSmiles={setSmiles}
              examples={examples}
              loading={loading}
              error={error}
              status={status}
              prediction={prediction}
              onPredict={runPrediction}
            />
          </div>
        </section>

        <PredictionSurface prediction={prediction} loading={loading} />
        <MetricsPanel metrics={metrics} />
        <Writeup />
      </main>
    </div>
  );
}

function Header() {
  return (
    <header className="topbar">
      <a className="brand" href="#predict" aria-label="HelixADMET home">
        <Atom size={22} />
        <strong>HELIX<span>ADMET</span></strong>
      </a>
      <nav aria-label="Primary navigation">
        <a href="#predict">Predict</a>
        <a href="#results">Results</a>
        <a href="#metrics">Metrics</a>
        <a href="#pipeline">Pipeline</a>
      </nav>
      <a className="launch" href="#console">
        Launch console
      </a>
    </header>
  );
}

function Predictor({
  smiles,
  setSmiles,
  examples,
  loading,
  error,
  status,
  prediction,
  onPredict
}) {
  return (
    <form
      className="predictor"
      onSubmit={(event) => {
        event.preventDefault();
        onPredict();
      }}
    >
      <div className="panel-kicker">
        <FlaskConical size={16} />
        Enter SMILES
      </div>
      <textarea
        value={smiles}
        onChange={(event) => setSmiles(event.target.value)}
        spellCheck="false"
        rows="3"
        aria-label="SMILES input"
      />

      <div className="control-row">
        <button className="acid-button" type="submit" disabled={loading}>
          {loading ? <Loader2 className="spin" size={16} /> : <ArrowRight size={16} />}
          Predict ADMET
        </button>
        <span className="status-pill" data-mode={status?.mode || "loading"}>
          {status?.mode === "trained" ? <CheckCircle2 size={15} /> : <AlertTriangle size={15} />}
          {status?.mode === "trained" ? "Trained models online" : "Fallback mode"}
        </span>
      </div>

      <div className="example-row" aria-label="Example molecules">
        {examples.map((item) => (
          <button
            className={item.smiles === prediction?.smiles ? "chip active" : "chip"}
            key={item.name}
            type="button"
            onClick={() => onPredict(item.smiles)}
          >
            {item.name}
          </button>
        ))}
      </div>

      {error ? <p className="error-text">{error}</p> : null}
      {status?.warning ? <p className="warning-text">{status.warning}</p> : null}

      <div className="model-source">
        <Database size={15} />
        <span>{status?.source || "Mannatkathuria/SMILES_TO_ADMET"}</span>
        <span>{status?.fingerprint || "Morgan/ECFP fingerprint"}</span>
      </div>
    </form>
  );
}

function PredictionSurface({ prediction, loading }) {
  const endpoints = prediction?.endpoints || [];

  return (
    <section className="results-section" id="results">
      <div className="result-header">
        <div>
          <div className="eyebrow">
            <span />
            Prediction for
          </div>
          <h2>{prediction?.canonical_smiles || "Awaiting molecule"}</h2>
        </div>
        <div className="summary-strip">
          <div>
            <small>Ready score</small>
            <strong>{prediction?.summary?.readiness_score ?? "--"}</strong>
          </div>
          <div>
            <small>Favorable</small>
            <strong>
              {prediction?.summary
                ? `${prediction.summary.favorable_endpoints}/${prediction.summary.endpoint_count}`
                : "--"}
            </strong>
          </div>
          <div>
            <small>Status</small>
            <strong>{loading ? "Running" : prediction ? "Complete" : "Idle"}</strong>
          </div>
        </div>
      </div>

      <div className="results-layout">
        <MoleculeViz smiles={prediction?.canonical_smiles || DEFAULT_SMILES} />
        <DescriptorPanel descriptors={prediction?.descriptors} headline={prediction?.summary?.headline} />
      </div>

      <div className="endpoint-grid">
        {endpoints.length
          ? endpoints.map((endpoint, index) => (
              <EndpointCard endpoint={endpoint} index={index} key={endpoint.key} />
            ))
          : Array.from({ length: 5 }).map((_, index) => (
              <div className="endpoint-card skeleton" key={index}>
                <div />
                <div />
                <div />
              </div>
            ))}
      </div>
    </section>
  );
}

function MoleculeViz({ smiles }) {
  const graph = useMemo(() => createMoleculeGraph(smiles), [smiles]);

  return (
    <figure className="molecule-panel" aria-label="Molecular graph preview">
      <svg viewBox="0 0 520 300" role="img">
        <defs>
          <filter id="glow">
            <feGaussianBlur stdDeviation="3" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>
        {graph.links.map((link) => (
          <line
            key={link.id}
            x1={link.x1}
            y1={link.y1}
            x2={link.x2}
            y2={link.y2}
            className="bond"
          />
        ))}
        {graph.nodes.map((node) => (
          <g key={node.id} filter={node.atom !== "C" ? "url(#glow)" : undefined}>
            <circle cx={node.x} cy={node.y} r={node.radius} fill={node.color} />
            <text x={node.x} y={node.y + 4}>
              {node.atom}
            </text>
          </g>
        ))}
      </svg>
      <figcaption>
        <span>FIG.01</span>
        <span>Conformational sketch</span>
      </figcaption>
    </figure>
  );
}

function DescriptorPanel({ descriptors, headline }) {
  const rows = [
    ["MW", descriptors?.molecular_weight],
    ["LogP", descriptors?.logp],
    ["TPSA", descriptors?.tpsa],
    ["HBD", descriptors?.h_donors],
    ["HBA", descriptors?.h_acceptors],
    ["RotB", descriptors?.rotatable_bonds],
    ["Rings", descriptors?.rings],
    ["Lipinski", descriptors?.lipinski_violations]
  ];

  return (
    <aside className="descriptor-panel">
      <div className="panel-kicker">
        <Pill size={16} />
        Molecular descriptors
      </div>
      <p>{headline || "Predicted endpoints appear after inference completes."}</p>
      <dl>
        {rows.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value ?? "--"}</dd>
          </div>
        ))}
      </dl>
    </aside>
  );
}

function EndpointCard({ endpoint, index }) {
  const Icon = CATEGORY_ICONS[endpoint.category] || Activity;
  const metricLabel = endpoint.task === "classification" ? "ROC/AUPRC" : "RMSE/R2";
  const metricValue =
    endpoint.task === "classification"
      ? formatPair(endpoint.metric?.roc_auc, endpoint.metric?.auprc)
      : formatPair(endpoint.metric?.rmse, endpoint.metric?.r2);

  return (
    <article className={endpoint.favorable ? "endpoint-card favorable" : "endpoint-card risk"}>
      <div className="endpoint-top">
        <div>
          <span className="index">{String(index + 1).padStart(2, "0")} / {endpoint.short_label}</span>
          <h3>{endpoint.label}</h3>
        </div>
        <RadialGauge score={endpoint.score} favorable={endpoint.favorable} />
      </div>

      <div className="endpoint-value">
        <strong>{endpoint.display}</strong>
        <span>{endpoint.unit}</span>
      </div>

      <div className="verdict-row">
        <span>{endpoint.verdict}</span>
        <small>
          <Icon size={14} />
          {endpoint.category}
        </small>
      </div>

      <p>{endpoint.description}</p>

      <div className="metric-line">
        <span>{metricLabel}</span>
        <strong>{metricValue}</strong>
      </div>
    </article>
  );
}

function RadialGauge({ score, favorable }) {
  const radius = 28;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (Math.max(0, Math.min(score, 100)) / 100) * circumference;

  return (
    <svg className="radial" viewBox="0 0 72 72" aria-hidden="true">
      <circle cx="36" cy="36" r={radius} className="rail" />
      <circle
        cx="36"
        cy="36"
        r={radius}
        className={favorable ? "arc good" : "arc bad"}
        strokeDasharray={circumference}
        strokeDashoffset={offset}
      />
    </svg>
  );
}

function MetricsPanel({ metrics }) {
  const endpoints = metrics?.endpoints ? Object.values(metrics.endpoints) : [];

  return (
    <section className="metrics-section" id="metrics">
      <div className="section-head">
        <div className="eyebrow">
          <span />
          Held-out evaluation
        </div>
        <h2>Scaffold split metrics, zero shared Murcko scaffolds.</h2>
        <p>
          Classification endpoints report ROC-AUC and AUPRC. Regression endpoints
          report RMSE and R2. These values are generated by the bundled evaluator.
        </p>
      </div>

      <div className="metric-table">
        {endpoints.length ? (
          endpoints.map((item) => <MetricRow item={item} key={item.key} />)
        ) : (
          <p className="muted">
            Metrics will populate after running the backend evaluator.
          </p>
        )}
      </div>
    </section>
  );
}

function MetricRow({ item }) {
  const isClassification = item.task === "classification";
  return (
    <article className="metric-row">
      <div>
        <span>{item.category}</span>
        <strong>{item.label}</strong>
      </div>
      <div>
        <span>Rows</span>
        <strong>{item.dataset_rows}</strong>
      </div>
      <div>
        <span>Test</span>
        <strong>{item.test_molecules}</strong>
      </div>
      <div>
        <span>{isClassification ? "ROC-AUC" : "RMSE"}</span>
        <strong>{isClassification ? item.roc_auc : item.rmse}</strong>
      </div>
      <div>
        <span>{isClassification ? "AUPRC" : "R2"}</span>
        <strong>{isClassification ? item.auprc : item.r2}</strong>
      </div>
      <div className="leakage">
        <CheckCircle2 size={15} />
        {item.scaffold_overlap} overlap
      </div>
    </article>
  );
}

function Writeup() {
  const items = [
    {
      n: "01",
      title: "What worked",
      body: "Morgan fingerprints plus XGBoost gave a reliable baseline that trains quickly, serves fast, and covers absorption, distribution, and metabolism without leaking scaffolds across train and test."
    },
    {
      n: "02",
      title: "What failed",
      body: "The supplied artifact does not contain a true toxicity or excretion model, so the interface does not pretend CYP2D6 is hERG or clearance. A GNN was also avoided because the baseline is easier to defend under demo pressure."
    },
    {
      n: "03",
      title: "Next lift",
      body: "Add hERG, Ames, and clearance endpoints from TDC, then calibrate probabilities per endpoint. The UI is already shaped to accept those cards without changing the prediction workflow."
    }
  ];

  return (
    <section className="pipeline-section" id="pipeline">
      <div className="section-head">
        <div className="eyebrow">
          <span />
          Build note
        </div>
        <h2>What we tried, what held up, what stays honest.</h2>
      </div>

      <div className="chapters">
        {items.map((item) => (
          <article className="chapter" key={item.n}>
            <span>{item.n}</span>
            <h3>{item.title}</h3>
            <p>{item.body}</p>
          </article>
        ))}
      </div>
    </section>
  );
}

function createMoleculeGraph(smiles) {
  const tokens = (smiles.match(/Cl|Br|[A-Z][a-z]?|[cnops]/g) || ["C", "N", "O"]).slice(0, 20);
  const colors = {
    C: "#f4f4ef",
    N: "#5bd7ff",
    O: "#ff3d72",
    S: "#ffd166",
    P: "#d4ff00",
    F: "#d4ff00",
    Cl: "#d4ff00",
    Br: "#ff9d42"
  };

  const nodes = tokens.map((atom, index) => {
    const turn = index * 0.78;
    const radius = 28 + index * 5.6;
    const x = 260 + Math.cos(turn) * radius;
    const y = 148 + Math.sin(turn) * radius * 0.64;
    const normalized = atom[0].toUpperCase() + atom.slice(1);
    return {
      id: `${atom}-${index}`,
      atom,
      x,
      y,
      radius: normalized === "C" ? 8 : 10,
      color: colors[normalized] || "#bfc7c1"
    };
  });

  const links = nodes.slice(1).map((node, index) => ({
    id: `${nodes[index].id}-${node.id}`,
    x1: nodes[index].x,
    y1: nodes[index].y,
    x2: node.x,
    y2: node.y
  }));

  return { nodes, links };
}

function formatPair(first, second) {
  if (first === undefined || second === undefined) return "--";
  return `${Number(first).toFixed(2)} / ${Number(second).toFixed(2)}`;
}

export default App;
