import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  ArrowRight,
  BarChart3,
  Brain,
  Database,
  Dna,
  FlaskConical,
  Home,
  Info,
  Layers3,
  Microscope,
  RefreshCw,
  Search,
  ShieldCheck,
  Shuffle,
  Sparkles,
  Target,
  X
} from "lucide-react";

import api from "./api";

const CANCERS = [
  {
    id: "breast",
    name: "Breast Cancer",
    description: "Explore candidate bispecific target pairs in breast cancer.",
    icon: Activity,
    color: "rose"
  },
  {
    id: "liver",
    name: "Liver Cancer",
    description: "Explore candidate bispecific target pairs in liver cancer.",
    icon: Layers3,
    color: "amber"
  },
  {
    id: "colorectal",
    name: "Colorectal Cancer",
    description: "Explore candidate bispecific target pairs in colorectal cancer.",
    icon: Microscope,
    color: "blue"
  }
];

const EVIDENCE_URL = "/pair_evidence_records.json";

function getValue(object, keys, fallback = null) {
  for (const key of keys) {
    if (
      object &&
      object[key] !== undefined &&
      object[key] !== null
    ) {
      return object[key];
    }
  }

  return fallback;
}

function getGenes(pair) {
  const pairId = getValue(pair, ["pair_id", "pair"], "");

  if (typeof pairId === "string" && pairId.includes("__")) {
    return pairId.split("__");
  }

  return [
    getValue(pair, ["target_1", "gene_a", "target_a"], ""),
    getValue(pair, ["target_2", "gene_b", "target_b"], "")
  ];
}

function normalizePair(a, b) {
  return [a, b].sort().join("__");
}

function formatNumber(value, digits = 2) {
  if (
    value === null ||
    value === undefined ||
    value === "" ||
    value === "—"
  ) {
    return "Unavailable";
  }

  const number = Number(value);

  return Number.isFinite(number)
    ? number.toFixed(digits)
    : String(value);
}

function formatPercent(value, digits = 2) {
  const formatted = formatNumber(value, digits);
  return formatted === "Unavailable" ? formatted : `${formatted}%`;
}

function getActivity(target) {
  return target?.target_activity || {};
}

function getNormalTissue(target) {
  return target?.normal_tissue || {};
}

export default function App() {
  const [page, setPage] = useState("home");
  const [apiStatus, setApiStatus] = useState("checking");

  useEffect(() => {
    api.getCancers()
      .then(() => setApiStatus("online"))
      .catch(() => setApiStatus("offline"));
  }, []);

  useEffect(() => {
    const goHome = () => setPage("home");

    window.addEventListener("go-home", goHome);

    return () => {
      window.removeEventListener("go-home", goHome);
    };
  }, []);

  return (
    <div className="app-shell">

      <header className="topbar">
        <button
          className="brand"
          onClick={() => setPage("home")}
        >
          <span className="brand-mark">
            <Dna size={22} />
          </span>

          <span>
            <b>BiSpec</b>
            <small>PAIRWISE AI</small>
          </span>
        </button>

        <nav className="navigation">
          <button
            className={page === "home" ? "active" : ""}
            onClick={() => setPage("home")}
          >
            Overview
          </button>

          <button
            className={page === "workspace" ? "active" : ""}
            onClick={() => setPage("workspace")}
          >
            Pair Explorer
          </button>

          <button
            className={page === "method" ? "active" : ""}
            onClick={() => setPage("method")}
          >
            Methodology
          </button>
        </nav>

        <div className={`api-status ${apiStatus}`}>
          <span />

          {apiStatus === "online"
            ? "API Connected"
            : apiStatus === "offline"
              ? "API Offline"
              : "Connecting"}
        </div>
      </header>

      <main>
        {page === "home" && (
          <HomePage
            onOpen={(cancer) => {
              sessionStorage.setItem("selectedCancer", cancer);
              setPage("workspace");
            }}
          />
        )}

        {page === "workspace" && <Workspace />}

        {page === "method" && <Methodology />}
      </main>

      <footer>
        <b>BiSpec Pairwise AI</b>
        <span>
          Research-use platform · Not for clinical decision-making
        </span>
      </footer>

    </div>
  );
}

function HomePage({ onOpen }) {
  return (
    <div className="page-container">

      <section className="hero">
        <div>
          <div className="eyebrow">
            COMPUTATIONAL BIOLOGY · PAIRWISE PRIORITISATION
          </div>

          <h1>
            Explore the biology
            <br />
            behind <em>every pair.</em>
          </h1>

          <p>
            A research platform for exploring and prioritising
            bispecific antibody target pairs across different
            cancer types using integrated biological evidence
            and machine learning.
          </p>

          <button
            className="primary-button"
            onClick={() => onOpen("breast")}
          >
            Start Exploring
            <ArrowRight size={17} />
          </button>

          <div className="hero-note">
            <ShieldCheck size={16} />
            Evidence-led research support, not a clinical recommendation.
          </div>
        </div>

        <div className="hero-visual">
          <div className="visual-circle">
            <Dna size={70} />
            <span>
              PAIRWISE
              <br />
              EVIDENCE
            </span>
          </div>

          <div className="visual-label label-one">
            TARGET A
          </div>

          <div className="visual-label label-two">
            TARGET B
          </div>

          <div className="visual-caption">
            TWO TARGETS · ONE RESEARCH QUESTION
          </div>
        </div>
      </section>

      <section className="section-heading">
        <div>
          <div className="eyebrow">SELECT A CANCER TYPE</div>
          <h2>Choose your research workspace</h2>
          <p>
            Each workspace provides cancer-specific pair exploration.
          </p>
        </div>

        <span className="section-count">
          03 WORKSPACES
        </span>
      </section>

      <div className="cancer-grid">
        {CANCERS.map(cancer => {
          const Icon = cancer.icon;

          return (
            <button
              className={`cancer-card ${cancer.color}`}
              key={cancer.id}
              onClick={() => onOpen(cancer.id)}
            >
              <div className="card-top">
                <span>{cancer.id.toUpperCase()}</span>
                <ArrowRight size={19} />
              </div>

              <div className="cancer-icon">
                <Icon size={25} />
              </div>

              <h3>{cancer.name}</h3>
              <p>{cancer.description}</p>

              <div className="card-bottom">
                OPEN WORKSPACE
                <ArrowRight size={15} />
              </div>
            </button>
          );
        })}
      </div>

      <section className="how-strip">
        <Sparkles size={22} />

        <div>
          <b>
            From candidate pair to evidence-informed comparison
          </b>

          <p>
            Explore rankings, inspect evidence, and compare candidate combinations.
          </p>
        </div>
      </section>

    </div>
  );
}
function Workspace() {
  const [cancer, setCancer] = useState(
    sessionStorage.getItem("selectedCancer") || "breast"
  );

  const [pairs, setPairs] = useState([]);
  const [topPairs, setTopPairs] = useState([]);
  const [targets, setTargets] = useState([]);
  const [evidenceRecords, setEvidenceRecords] = useState([]);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [targetA, setTargetA] = useState("");
  const [targetB, setTargetB] = useState("");

  const [evaluation, setEvaluation] = useState(null);
  const [evidence, setEvidence] = useState(null);
  const [interpretation, setInterpretation] = useState(null);

  const [evaluating, setEvaluating] = useState(false);
  const [aiLoading, setAiLoading] = useState(false);

  const [candidateA, setCandidateA] = useState("");
  const [candidateB, setCandidateB] = useState("");
  const [comparison, setComparison] = useState(null);
  const [comparing, setComparing] = useState(false);

  const [searchA, setSearchA] = useState("");
  const [searchB, setSearchB] = useState("");
  const [openA, setOpenA] = useState(false);
  const [openB, setOpenB] = useState(false);

  const selectedCancer = CANCERS.find(
    item => item.id === cancer
  );

  // Load cancer-specific data and integrated biological evidence.
  useEffect(() => {
    let cancelled = false;

    async function loadData() {
      setLoading(true);
      setError("");

      setPairs([]);
      setTopPairs([]);
      setTargets([]);
      setEvidenceRecords([]);

      setTargetA("");
      setTargetB("");

      setEvaluation(null);
      setEvidence(null);
      setInterpretation(null);
      setComparison(null);

      sessionStorage.setItem("selectedCancer", cancer);

      try {
        const [
          allPairs,
          top,
          availableTargets,
          evidenceResponse
        ] = await Promise.all([
          api.getPairs(cancer),
          api.getTop20(cancer),
          api.getTargets(cancer),
          fetch(EVIDENCE_URL).then(response => {
            if (!response.ok) {
              throw new Error("Could not load pair evidence JSON.");
            }
            return response.json();
          })
        ]);

        if (cancelled) return;

        setPairs(Array.isArray(allPairs) ? allPairs : []);
        setTopPairs(Array.isArray(top) ? top : []);

        const names = (
          Array.isArray(availableTargets) ? availableTargets : []
        )
          .map(item =>
            typeof item === "string"
              ? item
              : item.target || item.gene || item.name
          )
          .filter(Boolean);

        setTargets([...new Set(names)].sort());

        setEvidenceRecords(
          Array.isArray(evidenceResponse)
            ? evidenceResponse
            : evidenceResponse.records || []
        );

      } catch (err) {
        if (!cancelled) {
          setError(
            err.message || "Could not load cancer-specific data."
          );
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    loadData();

    return () => {
      cancelled = true;
    };
  }, [cancer]);

  // Identify valid evaluated pairs.
  const validPairs = useMemo(() => {
    return pairs
      .map(pair => ({
        raw: pair,
        genes: getGenes(pair)
      }))
      .filter(item =>
        item.genes[0] &&
        item.genes[1] &&
        item.genes[0] !== "—" &&
        item.genes[1] !== "—"
      );
  }, [pairs]);

  const availableGenes = useMemo(
    () => new Set(validPairs.flatMap(item => item.genes)),
    [validPairs]
  );

  const pairOptions = useMemo(() => {
    return validPairs.map(item => ({
      id: normalizePair(item.genes[0], item.genes[1]),
      label: item.genes.join(" + ")
    }));
  }, [validPairs]);

  // Find the exact cancer-specific evidence record.
  function findPairEvidence(geneA, geneB) {
    const wantedPair = normalizePair(geneA, geneB);

    return evidenceRecords.find(record => {
      return (
        record.cancer?.toLowerCase() === cancer.toLowerCase() &&
        record.pair_id === wantedPair
      );
    }) || null;
  }

  // Random evaluated pair.
  function selectRandomPair() {
    if (!validPairs.length) {
      setError("No evaluated pairs are available.");
      return;
    }

    const selected =
      validPairs[Math.floor(Math.random() * validPairs.length)];

    setTargetA(selected.genes[0]);
    setTargetB(selected.genes[1]);

    setSearchA("");
    setSearchB("");

    setEvaluation(null);
    setEvidence(null);
    setInterpretation(null);
    setError("");
  }

  // Evaluate selected pair.
  async function evaluatePair() {
    if (!targetA || !targetB) {
      setError("Please select both targets.");
      return;
    }

    if (targetA === targetB) {
      setError("Please select two different targets.");
      return;
    }

    const wantedPair = normalizePair(targetA, targetB);

    const isValidPair = validPairs.some(item =>
      normalizePair(item.genes[0], item.genes[1]) === wantedPair
    );

    if (!isValidPair) {
      setError("This target pair is not present in the evaluated model output.");
      return;
    }

    setEvaluating(true);
    setError("");

    setEvaluation(null);
    setEvidence(null);
    setInterpretation(null);

    try {
      const [rankResult, evidenceResult] = await Promise.all([
        api.comparePair(cancer, targetA, targetB),
        api.getEvidence(cancer, targetA, targetB)
      ]);

      const localEvidence = findPairEvidence(targetA, targetB);

      setEvaluation(rankResult);

      setEvidence({
        api: evidenceResult,
        local: localEvidence
      });

    } catch (err) {
      setError(
        err.message || "Pair evaluation failed."
      );
    } finally {
      setEvaluating(false);
    }
  }

  // Generate evidence-grounded GPT explanation.
  async function explainPair() {
    if (!evaluation) return;

    setAiLoading(true);
    setError("");
    setInterpretation(null);

    try {
      const result = await api.interpretPair(
        cancer,
        targetA,
        targetB
      );

      setInterpretation(result);

    } catch (err) {
      setError(
        "AI explanation failed: " +
        (err.message || "Check the backend and OpenAI configuration.")
      );
    } finally {
      setAiLoading(false);
    }
  }

  // Compare two evaluated candidate pairs.
  async function compareCandidates() {
    setComparison(null);
    setError("");

    if (!candidateA || !candidateB) {
      setError("Please select both candidate pairs.");
      return;
    }

    if (candidateA === candidateB) {
      setError("Please select two different pairs.");
      return;
    }

    const [a1, a2] = candidateA.split("__");
    const [b1, b2] = candidateB.split("__");

    setComparing(true);

    try {
      const results = await Promise.all([
        api.comparePair(cancer, a1, a2),
        api.comparePair(cancer, b1, b2)
      ]);

      setComparison({
        ranking: results,
        evidence: [
          findPairEvidence(a1, a2),
          findPairEvidence(b1, b2)
        ]
      });

    } catch (err) {
      setError(
        err.message || "Candidate comparison failed."
      );
    } finally {
      setComparing(false);
    }
  }

  const filteredA = targets.filter(gene =>
    gene.toLowerCase().includes(searchA.toLowerCase())
  );

  const filteredB = targets.filter(gene =>
    gene.toLowerCase().includes(searchB.toLowerCase())
  );

  return (
    <div className="page-container workspace">

      <div className="workspace-header">
        <div>
          <button
            className="back-button"
            onClick={() =>
              window.dispatchEvent(new Event("go-home"))
            }
          >
            <Home size={14} />
            Return to overview
          </button>

          <div className="eyebrow">
            CANCER-SPECIFIC WORKSPACE
          </div>

          <h1>
            {selectedCancer?.name}
            {" "}
            <span>Pair Explorer</span>
          </h1>

          <p>
            Explore ranked pairs and evaluate candidate combinations.
          </p>
        </div>

        <label className="cancer-dropdown">
          CANCER TYPE

          <select
            value={cancer}
            onChange={event => setCancer(event.target.value)}
          >
            {CANCERS.map(item => (
              <option key={item.id} value={item.id}>
                {item.name}
              </option>
            ))}
          </select>
        </label>
      </div>

      {error && (
        <div className="error-message">
          <Info size={17} />

          {error}

          <button onClick={() => setError("")}>
            <X size={15} />
          </button>
        </div>
      )}

      {loading ? (
        <div className="loading-box">
          <RefreshCw className="spin" />
          Loading cancer-specific data...
        </div>
      ) : (
        <>
          <div className="stats-grid">

            <div className="stat-card">
              <span>Evaluated pairs</span>
              <b>{pairs.length}</b>
              <small>Available in current model output</small>
            </div>

            <div className="stat-card">
              <span>Available targets</span>
              <b>{targets.length}</b>
              <small>Derived from evaluated pairs</small>
            </div>

            <div className="stat-card">
              <span>Top-ranked pair</span>
              <b className="small-stat">
                {topPairs.length
                  ? getGenes(topPairs[0]).join(" + ")
                  : "—"}
              </b>
              <small>Based on model ranking</small>
            </div>

          </div>

          <section className="content-card">
            <div className="card-heading">
              <div>
                <div className="eyebrow">
                  01 · RANKED RESULTS
                </div>

                <h2>Top 20 target pairs</h2>

                <p>
                  Pairs ordered by the pairwise ranking model.
                </p>
              </div>

              <span className="count-badge">
                {topPairs.length} PAIRS
              </span>
            </div>

            {topPairs.length ? (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>RANK</th>
                      <th>TARGET PAIR</th>
                      <th>PERCENTILE</th>
                      <th>STATUS</th>
                    </tr>
                  </thead>

                  <tbody>
                    {topPairs.slice(0, 20).map((pair, index) => {
                      const rank = getValue(
                        pair,
                        ["rank", "xgboost_rank"],
                        index + 1
                      );

                      const percentile = getValue(
                        pair,
                        ["percentile", "model_percentile"],
                        null
                      );

                      return (
                        <tr key={getValue(pair, ["pair_id"], index)}>
                          <td>{rank}</td>

                          <td>
                            <b>{getGenes(pair).join(" + ")}</b>
                          </td>

                          <td>
                            {percentile === null
                              ? "Unavailable"
                              : formatPercent(percentile, 1)}
                          </td>

                          <td>
                            <span className="available-tag">
                              Evaluated
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="empty-message">
                No top-pair data returned by the API.
              </p>
            )}
          </section>

          <section className="content-card">

            <div className="card-heading">
              <div>
                <div className="eyebrow">
                  02 · PAIR EVALUATION
                </div>

                <h2>Evaluate a target pair</h2>

                <p>
                  Select two targets or generate a random evaluated pair.
                </p>
              </div>

              <button
                className="secondary-button"
                onClick={selectRandomPair}
              >
                <Shuffle size={15} />
                Random pair
              </button>
            </div>

            <div className="target-grid">

              <SearchableTarget
                label="TARGET A"
                value={targetA}
                onChange={setTargetA}
                search={searchA}
                setSearch={setSearchA}
                targets={filteredA}
                disabledTarget={targetB}
                open={openA}
                setOpen={setOpenA}
              />

              <div className="plus-sign">+</div>

              <SearchableTarget
                label="TARGET B"
                value={targetB}
                onChange={setTargetB}
                search={searchB}
                setSearch={setSearchB}
                targets={filteredB}
                disabledTarget={targetA}
                open={openB}
                setOpen={setOpenB}
              />

            </div>

            <div className="target-hint">
              <span>
                ● {availableGenes.size} targets in evaluated pair set
              </span>

              <span>
                Only targets with existing model rankings can be evaluated.
              </span>
            </div>

            <button
              className="primary-button"
              onClick={evaluatePair}
              disabled={
                evaluating ||
                !targetA ||
                !targetB
              }
            >
              {evaluating ? "Evaluating..." : "Evaluate Pair"}
              <ArrowRight size={16} />
            </button>

            {evaluation && (
              <>
                <EvaluationResult
                  result={evaluation}
                  targetA={targetA}
                  targetB={targetB}
                />

                <EvidencePanel evidence={evidence} />

                <div className="ai-action">
                  <div>
                    <b>
                      <Brain size={17} />
                      AI evidence interpretation
                    </b>

                    <p>
                      Generate a GPT explanation using retrieved pair-specific evidence.
                    </p>
                  </div>

                  <button
                    className="primary-button"
                    onClick={explainPair}
                    disabled={aiLoading}
                  >
                    {aiLoading ? "Generating..." : "Explain with AI"}
                    <Sparkles size={16} />
                  </button>
                </div>

                {interpretation && (
                  <InterpretationPanel result={interpretation} />
                )}
              </>
            )}

          </section>

          <section className="content-card">

            <div className="card-heading">
              <div>
                <div className="eyebrow">
                  03 · CANDIDATE COMPARISON
                </div>

                <h2>Compare two target pairs</h2>

                <p>
                  Compare model ranks and biological evidence.
                </p>
              </div>

              <BarChart3 size={26} />
            </div>

            <div className="comparison-selects">

              <label>
                CANDIDATE A

                <select
                  value={candidateA}
                  onChange={event => setCandidateA(event.target.value)}
                >
                  <option value="">Select candidate pair</option>

                  {pairOptions.map(item => (
                    <option key={item.id} value={item.id}>
                      {item.label}
                    </option>
                  ))}
                </select>
              </label>

              <div className="versus">VS</div>

              <label>
                CANDIDATE B

                <select
                  value={candidateB}
                  onChange={event => setCandidateB(event.target.value)}
                >
                  <option value="">Select candidate pair</option>

                  {pairOptions.map(item => (
                    <option key={item.id} value={item.id}>
                      {item.label}
                    </option>
                  ))}
                </select>
              </label>

            </div>

            <button
              className="primary-button"
              onClick={compareCandidates}
              disabled={
                comparing ||
                !candidateA ||
                !candidateB
              }
            >
              {comparing ? "Comparing..." : "Compare Candidates"}
              <ArrowRight size={16} />
            </button>

            {comparison && (
              <ComparisonResult comparison={comparison} />
            )}

          </section>

          <ResearchDisclaimer />
        </>
      )}

    </div>
  );
}
// SEARCHABLE TARGET DROPDOWN

function SearchableTarget({
  label,
  value,
  onChange,
  search,
  setSearch,
  targets,
  disabledTarget,
  open,
  setOpen
}) {
  return (
    <div className="target-dropdown">
      <span>{label}</span>

      <div className="target-select-box">
        <Target size={17} />

        <div className="searchable-target">
          <input
            value={open ? search : value}
            placeholder="Search or select target..."
            autoComplete="off"

            onFocus={() => {
              setOpen(true);
              setSearch("");
            }}

            onChange={event => {
              setSearch(event.target.value);
              onChange("");
              setOpen(true);
            }}

            onKeyDown={event => {
              if (event.key === "Escape") {
                setOpen(false);
                setSearch("");
              }

              if (event.key === "Enter" && targets.length > 0) {
                const first = targets.find(
                  gene => gene !== disabledTarget
                );

                if (first) {
                  onChange(first);
                  setSearch("");
                  setOpen(false);
                }
              }
            }}
          />

          {open && (
            <div className="target-search-results">
              {targets.length ? (
                targets.map(gene => (
                  <button
                    type="button"
                    key={gene}
                    disabled={gene === disabledTarget}

                    onMouseDown={event => event.preventDefault()}

                    onClick={() => {
                      onChange(gene);
                      setSearch("");
                      setOpen(false);
                    }}
                  >
                    {gene}
                  </button>
                ))
              ) : (
                <span>No matching targets</span>
              )}
            </div>
          )}
        </div>
      </div>

      {open && (
        <button
          type="button"
          className="dropdown-close"
          onClick={() => {
            setOpen(false);
            setSearch("");
          }}
        >
          Close
        </button>
      )}
    </div>
  );
}


// EVALUATION RESULT

function EvaluationResult({ result, targetA, targetB }) {
  const details = result?.pair_details || result || {};

  const rank = getValue(
    result,
    ["rank", "xgboost_rank"],
    getValue(details, ["rank", "xgboost_rank"], null)
  );

  const total = getValue(
    result,
    ["total_pairs"],
    getValue(details, ["total_pairs"], 136)
  );

  const percentile = getValue(
    result,
    ["percentile", "model_percentile"],
    getValue(details, ["percentile", "model_percentile"], null)
  );

  const pairId = normalizePair(targetA, targetB);

  return (
    <div className="result-panel">

      <div className="result-heading">
        <div>
          <div className="eyebrow">
            EVALUATION RESULT
          </div>

          <h3>{pairId.replaceAll("__", " + ")}</h3>
        </div>

        <span className="available-tag">
          Evaluated
        </span>
      </div>

      <div className="metrics-grid">

        <Metric
          label="PAIR RANK"
          value={rank === null ? "Unavailable" : `${rank} / ${total}`}
          note="Relative position among evaluated pairs"
        />

        <Metric
          label="MODEL PERCENTILE"
          value={
            percentile === null
              ? "Unavailable"
              : formatPercent(percentile, 1)
          }
          note="Relative to pairs in this cancer"
        />

        <Metric
          label="TARGET ACTIVITY"
          value="See target evidence below"
          note="Based on available RNA expression measurements"
        />

        <Metric
          label="NORMAL-TISSUE EVIDENCE"
          value="See tissue evidence below"
          note="Descriptive RNA and protein evidence"
        />

      </div>

      <div className="overall-score">
        <b>Overall Prioritisation Score</b>

        <strong>Not calculated</strong>

        <p>
          A validated composite scoring method is not currently available.
          No artificial score is displayed.
        </p>
      </div>

      <p className="result-note">
        Raw XGBoost scores are hidden. Rank represents relative
        ordering, not a probability, clinical efficacy or safety result.
      </p>

    </div>
  );
}


// SMALL METRIC CARD

function Metric({ label, value, note }) {
  return (
    <div className="metric-card">
      <span>{label}</span>
      <b>{value}</b>
      <small>{note}</small>
    </div>
  );
}


// BIOLOGICAL EVIDENCE PANEL

function EvidencePanel({ evidence }) {
  const record = evidence?.local;

  if (!record) {
    return (
      <div className="result-panel">
        <h3>Biological Evidence</h3>

        <p>
          No matching pair-specific evidence record was found
          in the integrated evidence dataset.
        </p>
      </div>
    );
  }

  const targetA = record.target_a || {};
  const targetB = record.target_b || {};

  const activityA = getActivity(targetA);
  const activityB = getActivity(targetB);

  const normalA = getNormalTissue(targetA);
  const normalB = getNormalTissue(targetB);

  const contexts = Array.isArray(record.pair_evidence)
    ? record.pair_evidence
    : [];

  // Highest observed context-specific double-positive percentage.
  const validContexts = contexts.filter(item =>
    Number.isFinite(Number(item.double_positive_pct))
  );

  const highestContext = validContexts.length
    ? [...validContexts].sort(
        (a, b) =>
          Number(b.double_positive_pct) -
          Number(a.double_positive_pct)
      )[0]
    : null;

  return (
    <div className="result-panel evidence-panel">

      <div className="eyebrow">
        RETRIEVED BIOLOGICAL EVIDENCE
      </div>

      <h3>
        <Database size={18} />
        Pair-specific evidence
      </h3>

      {/* TARGET ACTIVITY */}

      <div className="evidence-section">
        <h4>
          <Activity size={17} />
          Target activity
        </h4>

        <div className="comparison-grid">

          <TargetEvidenceCard
            name={targetA.gene}
            activity={activityA}
          />

          <TargetEvidenceCard
            name={targetB.gene}
            activity={activityB}
          />

        </div>
      </div>

      {/* NORMAL TISSUE */}

      <div className="evidence-section">
        <h4>
          <ShieldCheck size={17} />
          Normal-tissue evidence
        </h4>

        <div className="comparison-grid">

          <NormalTissueCard
            name={targetA.gene}
            normal={normalA}
          />

          <NormalTissueCard
            name={targetB.gene}
            normal={normalB}
          />

        </div>

        <p className="result-note">
          Normal-tissue RNA and IHC observations are descriptive
          evidence. They do not establish clinical safety, cell-surface
          localization or antibody accessibility.
        </p>
      </div>

      {/* PAIR CO-EXPRESSION */}

      <div className="evidence-section">
        <h4>
          <Dna size={17} />
          Pair co-expression
        </h4>

        {highestContext ? (
          <div className="metrics-grid">

            <Metric
              label="HIGHEST DOUBLE-POSITIVE"
              value={formatPercent(
                highestContext.double_positive_pct,
                2
              )}
              note="Highest observed context-specific percentage"
            />

            <Metric
              label="DOUBLE-POSITIVE CELLS"
              value={formatNumber(
                highestContext.double_positive_cells,
                0
              )}
              note="Observed in the selected context"
            />

            <Metric
              label="CONTEXT"
              value={getValue(
                highestContext,
                ["group", "cell_type", "context"],
                "Unavailable"
              )}
              note="Context associated with the highest percentage"
            />

            <Metric
              label="CELLS ANALYSED"
              value={formatNumber(
                highestContext.n_cells,
                0
              )}
              note="Total cells in this context"
            />

          </div>
        ) : (
          <p>
            Context-specific double-positive evidence is unavailable.
          </p>
        )}

        <p className="result-note">
          Number of available evidence contexts: {contexts.length}.
          The highest context-specific percentage is not a pooled
          cancer-wide percentage.
        </p>
      </div>

      {/* STRING */}

      <div className="evidence-section">
        <h4>
          <Database size={17} />
          Functional association
        </h4>

        <p>
          STRING association score:{" "}
          <b>
            {highestContext
              ? formatNumber(
                  highestContext.string_score,
                  3
                )
              : "Unavailable"}
          </b>
        </p>

        <p className="result-note">
          STRING functional association does not prove direct
          physical binding or bispecific antibody compatibility.
        </p>
      </div>

      <div className="evidence-warning">
        <Info size={17} />

        <span>
          These measurements are observational research evidence.
          RNA co-expression does not prove protein co-localisation,
          surface accessibility, efficacy or safety.
        </span>
      </div>

    </div>
  );
}


// TARGET ACTIVITY CARD

function TargetEvidenceCard({ name, activity }) {
  return (
    <div className="comparison-item">

      <small>TARGET ACTIVITY</small>

      <h3>{name || "Unknown target"}</h3>

      <strong>
        {getValue(activity, ["activity"], "Unavailable")}
      </strong>

      <span>
        Mean log1p expression:{" "}
        {formatNumber(activity.mean_log1p_expression, 4)}
      </span>

      <span>
        Cells expressing target:{" "}
        {formatPercent(
          activity.mean_pct_cells_expressing,
          2
        )}
      </span>

      <span>
        Observations:{" "}
        {formatNumber(activity.observations, 0)}
      </span>

      <p>
        {getValue(
          activity,
          ["interpretation"],
          "No activity interpretation available."
        )}
      </p>

    </div>
  );
}


// NORMAL-TISSUE CARD

function NormalTissueCard({ name, normal }) {
  return (
    <div className="comparison-item">

      <small>NORMAL-TISSUE EVIDENCE</small>

      <h3>{name || "Unknown target"}</h3>

      <strong>
        {normal.available
          ? "Evidence available"
          : "Unavailable"}
      </strong>

      <span>
        Maximum normal-tissue nTPM:{" "}
        {formatNumber(
          normal.maximum_normal_tissue_nTPM,
          2
        )}
      </span>

      <span>
        Median normal-tissue nTPM:{" "}
        {formatNumber(
          normal.median_normal_tissue_nTPM,
          2
        )}
      </span>

      <span>
        Tissues with RNA data:{" "}
        {formatNumber(
          normal.tissues_with_rna_data,
          0
        )}
      </span>

      <span>
        Tissues with nTPM ≥ 1:{" "}
        {formatNumber(
          normal.tissues_at_nTPM_ge_1,
          0
        )}
      </span>

      <span>
        IHC records:{" "}
        {formatNumber(normal.ihc_records, 0)}
      </span>

      <p>
        {getValue(
          normal,
          ["interpretation"],
          "No normal-tissue interpretation available."
        )}
      </p>

    </div>
  );
}
// GPT + RAG INTERPRETATION

function InterpretationPanel({ result }) {
  const text = getValue(
    result,
    ["interpretation", "answer", "response", "message"],
    ""
  );

  return (
    <div className="result-panel ai-result">

      <div className="eyebrow">
        <Sparkles size={14} />
        GPT + RAG INTERPRETATION
      </div>

      <h3>AI research explanation</h3>

      {text ? (
        <div className="ai-text">
          {text}
        </div>
      ) : (
        <p>
          The AI endpoint responded, but no recognised interpretation
          field was returned.
        </p>
      )}

      <p className="result-note">
        This explanation uses retrieved research evidence.
        It is not a clinical recommendation. Verify the underlying
        measurements before drawing conclusions.
      </p>

    </div>
  );
}


// CANDIDATE COMPARISON

function ComparisonResult({ comparison }) {
  const results = comparison.ranking || [];
  const evidence = comparison.evidence || [];

  if (results.length < 2) {
    return (
      <div className="comparison-result">
        Insufficient ranking information to compare both candidates.
      </div>
    );
  }

  const rankA = Number(
    getValue(results[0], ["rank", "xgboost_rank"], NaN)
  );

  const rankB = Number(
    getValue(results[1], ["rank", "xgboost_rank"], NaN)
  );

  let winner = "Model rank is unavailable for one or both candidates.";

  if (Number.isFinite(rankA) && Number.isFinite(rankB)) {
    if (rankA < rankB) {
      winner = "Candidate A has the better model rank.";
    } else if (rankB < rankA) {
      winner = "Candidate B has the better model rank.";
    } else {
      winner = "Both candidates have the same model rank.";
    }
  }

  return (
    <div className="comparison-result">

      <h3>Comparison Summary</h3>

      <p className="winner-text">
        {winner}
      </p>

      <div className="comparison-grid">

        {results.map((item, index) => {
          const record = evidence[index];

          const activityA = record?.target_a?.target_activity || {};
          const activityB = record?.target_b?.target_activity || {};

          const contexts = record?.pair_evidence || [];

          const validContexts = contexts.filter(context =>
            Number.isFinite(Number(context.double_positive_pct))
          );

          const highestContext = validContexts.length
            ? [...validContexts].sort(
                (a, b) =>
                  Number(b.double_positive_pct) -
                  Number(a.double_positive_pct)
              )[0]
            : null;

          return (
            <div className="comparison-item" key={index}>

              <small>
                Candidate {index === 0 ? "A" : "B"}
              </small>

              <h3>
                {String(
                  getValue(item, ["pair_id"], "Unknown pair")
                ).replaceAll("__", " + ")}
              </h3>

              <strong>
                Rank:{" "}
                {getValue(item, ["rank", "xgboost_rank"], "Unavailable")}
              </strong>

              <span>
                Percentile:{" "}
                {formatPercent(
                  getValue(item, ["percentile", "model_percentile"], null),
                  1
                )}
              </span>

              <span>
                Evidence contexts: {contexts.length}
              </span>

              <span>
                Highest double-positive:{" "}
                {highestContext
                  ? formatPercent(highestContext.double_positive_pct, 2)
                  : "Unavailable"}
              </span>

              <span>
                Target A activity:{" "}
                {getValue(activityA, ["activity"], "Unavailable")}
              </span>

              <span>
                Target B activity:{" "}
                {getValue(activityB, ["activity"], "Unavailable")}
              </span>

              <p>
                Normal-tissue evidence:
                {" "}
                {record?.target_a?.normal_tissue?.available ||
                record?.target_b?.normal_tissue?.available
                  ? "Available"
                  : "Unavailable"}
              </p>

            </div>
          );
        })}

      </div>

      <p className="result-note">
        This comparison describes model rankings and available
        biological evidence. A better rank does not establish
        greater clinical efficacy, safety or superiority.
      </p>

    </div>
  );
}


// RESEARCH DISCLAIMER

function ResearchDisclaimer() {
  return (
    <div className="disclaimer">

      <ShieldCheck size={20} />

      <div>
        <b>Research-use interpretation</b>

        <p>
          Model rank is a relative prioritisation result, not a
          probability of success, clinical efficacy or validated
          safety assessment. Single-cell RNA co-expression does not
          prove protein co-localisation or surface accessibility.
          Missing evidence must not be interpreted as a positive result.
        </p>
      </div>

    </div>
  );
}


// METHODOLOGY PAGE

function Methodology() {
  return (
    <div className="page-container methodology-page">

      <div className="eyebrow">
        PROJECT GUIDE
      </div>

      <h1>Methodology & Interpretation</h1>

      <p className="method-intro">
        Understand what the platform reports and how to interpret
        its research evidence.
      </p>

      <div className="method-grid">

        <article>
          <BarChart3 />

          <h3>Pair Rank</h3>

          <p>
            Shows the relative position of a target pair among
            evaluated pairs for the selected cancer.
          </p>
        </article>

        <article>
          <ShieldCheck />

          <h3>Normal-Tissue Evidence</h3>

          <p>
            Normal-tissue RNA and protein evidence require careful
            interpretation. No validated clinical safety score
            is currently available.
          </p>
        </article>

        <article>
          <Activity />

          <h3>Target Activity</h3>

          <p>
            Expression categories and measurements are descriptive.
            They do not establish target protein abundance or accessibility.
          </p>
        </article>

        <article>
          <FlaskConical />

          <h3>Model Limitations</h3>

          <p>
            Training preferences are weak evidence-derived labels,
            not clinical ground truth. Current model evaluation
            is in-sample.
          </p>
        </article>

        <article>
          <Brain />

          <h3>GPT + RAG</h3>

          <p>
            GPT explains retrieved pair-specific evidence.
            It should not invent measurements or change model rankings.
          </p>
        </article>

        <article>
          <Database />

          <h3>Biological Evidence</h3>

          <p>
            Co-expression and STRING associations provide research
            context. STRING functional associations do not prove
            direct physical binding.
          </p>
        </article>

      </div>

      <div className="disclaimer">

        <Info size={20} />

        <div>
          <b>Important scientific boundary</b>

          <p>
            Single-cell RNA expression alone does not prove surface
            protein abundance, accessibility, co-localisation,
            physical binding, bispecific compatibility, efficacy or safety.
          </p>
        </div>

      </div>

    </div>
  );
}