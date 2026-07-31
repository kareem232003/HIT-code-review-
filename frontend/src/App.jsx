import React, { useState, useEffect } from 'react';
import PRAnalyzerPopup from './components/PRAnalyzerPopup';
import PRAnalysisDashboard from './components/PRAnalysisDashboard';
import AnalysisHistory from './components/AnalysisHistory';
import { GitPullRequest, LayoutDashboard, History, Sparkles, Layers, Terminal } from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('popup'); // 'popup' | 'dashboard' | 'history'
  const [currentResult, setCurrentResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  const API_BASE = 'http://127.0.0.1:8000';

  const fetchHistory = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/history`);
      if (res.ok) {
        const data = await res.json();
        setHistory(data);
      }
    } catch (err) {
      console.warn("Could not fetch history:", err);
    }
  };

  useEffect(() => {
    fetchHistory();
  }, []);

  const handleAnalyze = async (repoUrl, prNumber) => {
    setIsLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/api/analyze-pr`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ repo_url: repoUrl, pr_number: prNumber }),
      });

      if (!res.ok) {
        throw new Error(`Analysis failed (HTTP ${res.status})`);
      }

      const data = await res.json();
      setCurrentResult(data);
      setActiveTab('dashboard');
      fetchHistory();
    } catch (err) {
      console.error("API call error:", err);
      setError(err.message || "Failed to analyze pull request");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#0d1117] text-[#c9d1d9] flex flex-col">
      {/* Top Navbar */}
      <header className="bg-[#161b22] border-b border-[#30363d] px-6 py-3 sticky top-0 z-50 shadow-md">
        <div className="max-w-7xl mx-auto flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <div className="bg-[#238636]/20 p-2 rounded-lg border border-[#238636]/40 text-[#3fb950]">
              <GitPullRequest className="w-6 h-6" />
            </div>
            <div>
              <h1 className="font-bold text-base text-white flex items-center space-x-2">
                <span>CodeReviewAI</span>
                <span className="text-[10px] bg-[#30363d] text-[#58a6ff] px-2 py-0.5 rounded-full font-mono">MVP Assistant</span>
              </h1>
              <p className="text-xs text-[#8b949e]">GitHub PR Merge Prediction & Explainable AI Review</p>
            </div>
          </div>

          {/* Navigation Tabs */}
          <div className="flex items-center space-x-2 bg-[#0d1117] p-1 rounded-lg border border-[#30363d]">
            <button
              onClick={() => setActiveTab('popup')}
              className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center space-x-1.5 transition-colors ${
                activeTab === 'popup' ? 'bg-[#21262d] text-white shadow' : 'text-[#8b949e] hover:text-white'
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              <span>Extension Popup</span>
            </button>

            <button
              onClick={() => setActiveTab('dashboard')}
              className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center space-x-1.5 transition-colors ${
                activeTab === 'dashboard' ? 'bg-[#21262d] text-white shadow' : 'text-[#8b949e] hover:text-white'
              }`}
            >
              <LayoutDashboard className="w-3.5 h-3.5" />
              <span>Full Dashboard</span>
            </button>

            <button
              onClick={() => setActiveTab('history')}
              className={`px-3 py-1.5 rounded-md text-xs font-medium flex items-center space-x-1.5 transition-colors ${
                activeTab === 'history' ? 'bg-[#21262d] text-white shadow' : 'text-[#8b949e] hover:text-white'
              }`}
            >
              <History className="w-3.5 h-3.5" />
              <span>History</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 space-y-6">
        {error && (
          <div className="bg-[#da3633]/10 border border-[#da3633]/40 text-[#f85149] p-4 rounded-xl text-xs font-medium flex items-center justify-between">
            <span>{error}</span>
            <button onClick={() => setError(null)} className="text-white hover:underline">Dismiss</button>
          </div>
        )}

        {activeTab === 'popup' && (
          <div className="flex flex-col items-center justify-center py-12 space-y-6">
            <div className="text-center space-y-2 max-w-md">
              <h2 className="text-xl font-bold text-white">Browser Extension Simulator</h2>
              <p className="text-xs text-[#8b949e]">
                Test the extension popup experience. Enter a GitHub repository and PR number to trigger the ML & LLM analysis pipeline.
              </p>
            </div>

            <PRAnalyzerPopup
              onAnalyze={handleAnalyze}
              isLoading={isLoading}
              currentResult={currentResult}
              onViewDetails={() => setActiveTab('dashboard')}
            />
          </div>
        )}

        {activeTab === 'dashboard' && (
          currentResult ? (
            <PRAnalysisDashboard data={currentResult} />
          ) : (
            <div className="bg-[#161b22] border border-[#30363d] rounded-xl p-12 text-center text-[#8b949e] space-y-4">
              <Sparkles className="w-10 h-10 mx-auto text-[#58a6ff] opacity-60" />
              <div className="space-y-1">
                <h3 className="text-base font-semibold text-white">No Active PR Analysis</h3>
                <p className="text-xs max-w-sm mx-auto">
                  Run an analysis from the Extension Popup or select a past record from History to view the complete breakdown.
                </p>
              </div>
              <button
                onClick={() => setActiveTab('popup')}
                className="bg-[#238636] hover:bg-[#2ea043] text-white text-xs font-semibold py-2 px-4 rounded-lg inline-flex items-center space-x-2"
              >
                <span>Go to Extension Popup</span>
              </button>
            </div>
          )
        )}

        {activeTab === 'history' && (
          <AnalysisHistory
            history={history}
            onSelectHistoryItem={(item) => {
              // Convert history item format to dashboard format
              setCurrentResult({
                repo: item.repo,
                pr_number: item.pr_number,
                title: item.title,
                author: item.author,
                created_at: item.analyzed_at,
                pr_summary: {
                  files: item.changed_files || 1,
                  additions: item.additions || 0,
                  deletions: item.deletions || 0,
                  total_changes: (item.additions || 0) + (item.deletions || 0)
                },
                model_decision: {
                  prediction: item.prediction,
                  raw_prediction: item.prediction?.includes('MERGED') && !item.prediction?.includes('UNLIKELY') ? 'MERGED' : 'NOT MERGED',
                  confidence: (item.probability * 100).toFixed(1),
                  probability: item.probability
                },
                explainability: item.explanation || {},
                ai_review: item.review || {},
                analyzed_at: item.analyzed_at
              });
              setActiveTab('dashboard');
            }}
          />
        )}
      </main>

      {/* Footer */}
      <footer className="bg-[#161b22] border-t border-[#30363d] px-6 py-4 text-center text-xs text-[#8b949e]">
        <p>CodeReviewAI Assistant MVP • Integrated FastAPI + Random Forest ML + Groq LLM + SQLite Persistence</p>
      </footer>
    </div>
  );
}
