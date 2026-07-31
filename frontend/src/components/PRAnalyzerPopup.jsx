import React, { useState } from 'react';
import { GitPullRequest, Search, CheckCircle2, XCircle, Sparkles, ArrowRight, Loader2 } from 'lucide-react';

export default function PRAnalyzerPopup({ onAnalyze, isLoading, currentResult, onViewDetails }) {
  const [repoInput, setRepoInput] = useState('facebook/react');
  const [prNumber, setPrNumber] = useState('12345');

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!repoInput) return;
    onAnalyze(repoInput, prNumber ? parseInt(prNumber, 10) : null);
  };

  return (
    <div className="w-full max-w-sm bg-[#161b22] border border-[#30363d] rounded-xl shadow-2xl overflow-hidden text-[#c9d1d9]">
      {/* Extension Header */}
      <div className="bg-[#0d1117] border-b border-[#30363d] px-4 py-3 flex items-center justify-between">
        <div className="flex items-center space-x-2">
          <div className="bg-[#238636]/20 p-1.5 rounded-lg border border-[#238636]/40 text-[#3fb950]">
            <GitPullRequest className="w-5 h-5" />
          </div>
          <div>
            <h2 className="font-semibold text-sm text-white">AI PR Reviewer</h2>
            <p className="text-[11px] text-[#8b949e]">GitHub Assistant Extension</p>
          </div>
        </div>
        <span className="text-[10px] bg-[#30363d] text-[#8b949e] px-2 py-0.5 rounded-full font-mono">v1.0 MVP</span>
      </div>

      <div className="p-4 space-y-4">
        {/* Input Form */}
        <form onSubmit={handleSubmit} className="space-y-3">
          <div>
            <label className="block text-xs font-medium text-[#8b949e] mb-1">GitHub Repository</label>
            <div className="relative">
              <input
                type="text"
                value={repoInput}
                onChange={(e) => setRepoInput(e.target.value)}
                placeholder="e.g. facebook/react"
                className="w-full bg-[#0d1117] border border-[#30363d] focus:border-[#58a6ff] rounded-lg px-3 py-2 text-xs text-white placeholder-[#484f58] focus:outline-none focus:ring-1 focus:ring-[#58a6ff]"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-[#8b949e] mb-1">Pull Request Number</label>
            <div className="relative">
              <span className="absolute left-3 top-2 text-xs text-[#8b949e] font-mono">#</span>
              <input
                type="text"
                value={prNumber}
                onChange={(e) => setPrNumber(e.target.value)}
                placeholder="12345"
                className="w-full bg-[#0d1117] border border-[#30363d] focus:border-[#58a6ff] rounded-lg pl-7 pr-3 py-2 text-xs text-white placeholder-[#484f58] focus:outline-none focus:ring-1 focus:ring-[#58a6ff]"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={isLoading}
            className="w-full bg-[#238636] hover:bg-[#2ea043] disabled:opacity-50 text-white text-xs font-semibold py-2.5 px-4 rounded-lg flex items-center justify-center space-x-2 transition-all shadow-md active:scale-[0.98]"
          >
            {isLoading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                <span>Analyzing PR...</span>
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4" />
                <span>Analyze PR</span>
              </>
            )}
          </button>
        </form>

        {/* Quick Result Preview */}
        {currentResult && (
          <div className="pt-3 border-t border-[#30363d] space-y-3 animate-fade-in">
            <div className="flex items-center justify-between">
              <span className="text-xs text-[#8b949e]">Prediction Result</span>
              <span className="text-[11px] text-[#8b949e] font-mono">PR #{currentResult.pr_number}</span>
            </div>

            <div className={`p-3 rounded-lg border flex items-center justify-between ${
              currentResult.model_decision.raw_prediction === 'MERGED'
                ? 'bg-[#238636]/10 border-[#238636]/40 text-[#3fb950]'
                : 'bg-[#da3633]/10 border-[#da3633]/40 text-[#f85149]'
            }`}>
              <div className="flex items-center space-x-2.5">
                {currentResult.model_decision.raw_prediction === 'MERGED' ? (
                  <CheckCircle2 className="w-6 h-6 shrink-0" />
                ) : (
                  <XCircle className="w-6 h-6 shrink-0" />
                )}
                <div>
                  <div className="text-xs font-bold uppercase tracking-wider">
                    {currentResult.model_decision.prediction}
                  </div>
                  <div className="text-[11px] opacity-90">
                    {currentResult.model_decision.confidence}% confidence
                  </div>
                </div>
              </div>
            </div>

            <button
              onClick={onViewDetails}
              className="w-full bg-[#21262d] hover:bg-[#30363d] text-[#c9d1d9] text-xs font-medium py-2 px-3 rounded-lg border border-[#30363d] flex items-center justify-center space-x-1.5 transition-colors"
            >
              <span>View Detailed Breakdown</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
