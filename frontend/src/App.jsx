import { useMemo, useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

const TABS = [
  {
    id: "intake",
    label: "Document Intake",
    description: "Upload and run analysis"
  },
  {
    id: "results",
    label: "Classification Output",
    description: "Scores, insights, segment evidence"
  },
  {
    id: "assistant",
    label: "Follow-up Assistant",
    description: "Context-aware Q and A"
  }
];

const formatScore = (value) => Number(value || 0).toFixed(2);

const scoreToPercent = (value, threshold) => {
  const target = Number(threshold || 1);
  const safe = Number(value || 0);
  return Math.max(0, Math.min(100, (safe / target) * 100));
};

const labelToneClass = (label) => {
  if (!label) return "tone-neutral";
  if (label === "Both Mitigation and Adaptation") return "tone-positive";
  if (label === "Mitigation") return "tone-mitigation";
  if (label === "Adaptation") return "tone-adaptation";
  return "tone-alert";
};

function ScoreCard({ title, value, threshold }) {
  const percent = scoreToPercent(value, threshold);
  return (
    <article className="metric-card">
      <div className="metric-head">
        <span>{title}</span>
        <strong>{formatScore(value)}</strong>
      </div>
      <div
        className="meter-track"
        role="progressbar"
        aria-valuenow={Math.round(percent)}
        aria-valuemin={0}
        aria-valuemax={100}
      >
        <div className="meter-fill" style={{ width: `${percent}%` }} />
      </div>
      <small>Threshold: {formatScore(threshold)}</small>
    </article>
  );
}

function TabButton({ active, label, description, onClick }) {
  return (
    <button
      type="button"
      className={`tab-btn ${active ? "active" : ""}`}
      onClick={onClick}
      aria-pressed={active}
    >
      <strong>{label}</strong>
      <span>{description}</span>
    </button>
  );
}

function App() {
  const [activeTab, setActiveTab] = useState("intake");
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [question, setQuestion] = useState("");
  const [chatAnswer, setChatAnswer] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [reportAnswer, setReportAnswer] = useState("");
  const [reportLoading, setReportLoading] = useState(false);

  const chatContext = useMemo(() => {
    if (!result) return "";
    return [
      result.summary,
      `Label: ${result.label}`,
      `Mitigation score: ${result.mitigation_final_score}`,
      `Adaptation score: ${result.adaptation_final_score}`
    ].join("\n");
  }, [result]);

  const onFileChange = (event) => {
    setFile(event.target.files?.[0] || null);
    setResult(null);
    setError("");
  };

  const classifyDocument = async () => {
    if (!file) {
      setError("Please choose a PDF, DOCX, or TXT file.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API_BASE_URL}/api/classify-document`, {
        method: "POST",
        body: formData
      });
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || "Classification failed.");
      }
      const data = await response.json();
      setResult(data);
      setActiveTab("results");
    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  };

  const askFollowUp = async () => {
    if (!question.trim()) return;
    setChatLoading(true);
    setChatAnswer("");

    try {
      const response = await fetch(`${API_BASE_URL}/api/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          question,
          context: chatContext
        })
      });
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || "Chat request failed.");
      }
      const data = await response.json();
      setChatAnswer(data.answer);
    } catch (err) {
      setChatAnswer(err.message || "Unable to fetch answer.");
    } finally {
      setChatLoading(false);
    }
  };

  const generateExplainabilityReport = async () => {
    if (!result) {
      setReportAnswer("No classification available. Please classify a document first.");
      return;
    }

    setReportLoading(true);
    setReportAnswer("");

    try {
      const response = await fetch(`${API_BASE_URL}/api/explainability-report`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          classification: result,
          question: question.trim() || null
        })
      });
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || "Explainability report request failed.");
      }
      const data = await response.json();
      setReportAnswer(data.markdown_report || data.narrative || "Report generated.");
    } catch (err) {
      setReportAnswer(err.message || "Unable to generate explainability report.");
    } finally {
      setReportLoading(false);
    }
  };

  const labelClass = labelToneClass(result?.label);

  const renderIntakeTab = () => (
    <div className="feature-body">
      <div className="section-head">
        <h2>Document Intake</h2>
        <span className="chip">{file ? "File attached" : "No file selected"}</span>
      </div>
      <div className="intake-layout">
        <div className="intake-main">
          <div className="upload-row">
            <input type="file" onChange={onFileChange} accept=".pdf,.docx,.txt" />
            <button type="button" onClick={classifyDocument} disabled={loading || !file}>
              {loading ? "Running Analysis..." : "Run Classification"}
            </button>
          </div>
          <p className="helper-text">Supported formats: PDF, DOCX, TXT</p>
          {file && (
            <p className="file-meta">
              {file.name} - {(file.size / 1024).toFixed(1)} KB
            </p>
          )}
          {error && <p className="error">{error}</p>}
        </div>
        <aside className="intake-note">
          <h3>Process Notes</h3>
          <p>
            Use this tab to upload one process note at a time. After processing, move to
            <strong> Classification Output</strong> for scoring and evidence.
          </p>
        </aside>
      </div>
    </div>
  );

  const renderResultsTab = () => (
    <div className="feature-body">
      <div className="section-head">
        <h2>Classification Output</h2>
        <span className={`result-chip ${labelClass}`}>
          {result?.label || (loading ? "In Progress" : "Awaiting Analysis")}
        </span>
      </div>

      {!result && !loading && (
        <div className="empty-state">
          Upload and classify a document in the intake tab to populate this section.
        </div>
      )}

      {loading && (
        <div className="loading-state" aria-live="polite">
          <div className="loading-line" />
          <div className="loading-line short" />
          <div className="loading-line" />
        </div>
      )}

      {result && (
        <>
          <div className="metrics-grid">
            <ScoreCard
              title="Mitigation Score"
              value={result.mitigation_final_score}
              threshold={result.threshold}
            />
            <ScoreCard
              title="Adaptation Score"
              value={result.adaptation_final_score}
              threshold={result.threshold}
            />
            <article className="metric-card">
              <div className="metric-head">
                <span>BSR Code</span>
                <strong>{result.bsr_code || "Not found"}</strong>
              </div>
              <div className="weights">
                <small>Mitigation weight: {formatScore(result.sector_weights?.mitigation)}</small>
                <small>Adaptation weight: {formatScore(result.sector_weights?.adaptation)}</small>
              </div>
            </article>
          </div>

          <div className="insight-grid">
            <article className="insight-card">
              <h3>Decision Summary</h3>
              <p className="summary">{result.summary}</p>
              <h4>Recommended Actions</h4>
              <ul>
                {(result.suggestions || []).map((suggestion) => (
                  <li key={suggestion}>{suggestion}</li>
                ))}
              </ul>
            </article>

            <article className="insight-card">
              <h3>Detected District Risks</h3>
              {result.districts?.length ? (
                <div className="district-list">
                  {result.districts.map((district) => (
                    <div key={`${district.district}-${district.risk_type}`} className="district-item">
                      <strong>{district.district}</strong>
                      <span>{district.risk_type}</span>
                      <em>{district.risk_level}</em>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="helper-text">
                  No district-based adaptation risk was detected in this document.
                </p>
              )}
            </article>
          </div>

          <h3 className="segment-title">Top Segment Signals</h3>
          <div className="segments">
            {result.segment_scores?.map((segment) => (
                <article key={segment.segment_index} className="segment-item">
                  <header>
                    <strong>Segment {segment.segment_index}</strong>
                    <span>
                      M: {formatScore(segment.mitigation_score)} | A: {formatScore(segment.adaptation_score)} | ML:{" "}
                      {formatScore(segment.ml_climate_score)}
                    </span>
                  </header>
                  <p>{segment.explanation}</p>
                  <small>
                  Keywords: {segment.keyword_hits?.join(", ") || "None"} | Risk actions:{" "}
                  {segment.risk_action_hits?.join(", ") || "None"}
                </small>
              </article>
            ))}
          </div>
        </>
      )}
    </div>
  );

  const renderAssistantTab = () => (
    <div className="feature-body">
      <div className="section-head">
        <h2>Follow-up Assistant</h2>
        <span className="chip">Context-aware Q and A</span>
      </div>
      <div className="assistant-actions">
        <button
          type="button"
          onClick={generateExplainabilityReport}
          disabled={reportLoading || !result}
        >
          {reportLoading ? "Building Report..." : "Generate Explainability Report"}
        </button>
      </div>
      <div className="chat-row">
        <textarea
          rows={5}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask for explanation, model tuning tips, or data improvements..."
        />
        <button type="button" onClick={askFollowUp} disabled={chatLoading || !question.trim()}>
          {chatLoading ? "Generating..." : "Ask Assistant"}
        </button>
      </div>
      {chatAnswer ? (
        <pre className="answer">{chatAnswer}</pre>
      ) : (
        <p className="helper-text">
          Ask questions about the latest classification. If no result exists, responses use only your prompt.
        </p>
      )}
      {reportAnswer && <pre className="answer report-answer">{reportAnswer}</pre>}
    </div>
  );

  return (
    <main className="page">
      <header className="panel topbar">
        <div className="brand-wrap">
          <img src="/union_bank_logo.png" alt="Union Bank of India logo" className="bank-logo" />
        </div>
        <div className="headline">
          <h1>Climate Finance Copilot</h1>
          <p>
            Use the left navigation to switch features. Each tab loads its workspace on the
            right.
          </p>
        </div>
        <aside className="workspace-card">
          <span>Workspace</span>
          <strong>Union Bank ESG Cell</strong>
        </aside>
      </header>

      <section className="workspace-shell">
        <aside className="panel sidebar">
          <h2>Features</h2>
          <nav className="tab-list">
            {TABS.map((tab) => (
              <TabButton
                key={tab.id}
                active={activeTab === tab.id}
                label={tab.label}
                description={tab.description}
                onClick={() => setActiveTab(tab.id)}
              />
            ))}
          </nav>
          <div className="sidebar-foot">
            <small>Status</small>
            <strong>{result?.label || "No classification yet"}</strong>
          </div>
        </aside>

        <section className="panel card content-panel">
          {activeTab === "intake" && renderIntakeTab()}
          {activeTab === "results" && renderResultsTab()}
          {activeTab === "assistant" && renderAssistantTab()}
        </section>
      </section>
    </main>
  );
}

export default App;
