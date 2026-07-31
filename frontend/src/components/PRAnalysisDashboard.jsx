import React from 'react';
import { 
  GitPullRequest, 
  CheckCircle2, 
  XCircle, 
  ShieldAlert, 
  HelpCircle, 
  FileCode, 
  Plus, 
  Minus, 
  Sparkles,
  TrendingUp,
  Brain,
  AlertTriangle,
  Lightbulb
} from 'lucide-react';

export default function PRAnalysisDashboard({ data }) {
  if (!data) return null;

  const isMerged = data.model_decision.raw_prediction === 'MERGED';
  const confidence = data.model_decision.confidence;
  const severity = data.ai_review.severity || 'Medium';

  const severityColor = {
    Low: 'bg-[#238636]/20 text-[#3fb950] border-[#238636]/40',
    Medium: 'bg-[#d29922]/20 text-[#d29922] border-[#d29922]/40',
    High: 'bg-[#da3633]/20 text-[#f85149] border-[#da3633]/40'
  }[severity] || 'bg-[#d29922]/20 text-[#d29922] border-[#d29922]/40';

  return (
    <div className="w-full space-y-6">
      {/* Top Banner & Title */}
      <div className="bg-[#161b22] border border-[#30363d] rounded-xl p-6 shadow-xl">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center space-x-2 text-[#8b949e] text-sm">
              <span className="font-mono">{data.repo}</span>
              <span>/</span>
              <span className="text-white font-mono font-semibold">#{data.pr_number}</span>
            </div>
            <h1 className="text-xl font-bold text-white leading-snug">{data.title}</h1>
            <p className="text-xs text-[#8b949e]">
              Opened by <span className="text-[#58a6ff] font-medium">@{data.author}</span> • Analyzed just now
            </p>
          </div>

          <div className="flex items-center space-x-3 bg-[#0d1117] p-3 rounded-lg border border-[#30363d] self-start md:self-auto">
            <div className="text-right">
              <div className="text-[10px] text-[#8b949e] uppercase font-semibold">ML Merge Likelihood</div>
              <div className={`text-base font-bold ${isMerged ? 'text-[#3fb950]' : 'text-[#f85149]'}`}>
                {data.model_decision.prediction}
              </div>
            </div>
            <div className={`px-3 py-1.5 rounded-lg border text-sm font-bold font-mono ${
              isMerged ? 'bg-[#238636]/20 text-[#3fb950] border-[#238636]/40' : 'bg-[#da3633]/20 text-[#f85149] border-[#da3633]/40'
            }`}>
              {confidence}%
            </div>
          </div>
        </div>
      </div>

      {/* Grid Layout for Metrics & Explainability */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        
        {/* Section 1: PR Summary Stats */}
        <div className="bg-[#161b22] border border-[#30363d] rounded-xl p-5 shadow-lg flex flex-col justify-between space-y-4">
          <div className="flex items-center space-x-2 border-b border-[#30363d] pb-3">
            <FileCode className="w-5 h-5 text-[#58a6ff]" />
            <h3 className="font-semibold text-sm text-white">PR Metrics Summary</h3>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div className="bg-[#0d1117] p-3 rounded-lg border border-[#30363d]">
              <span className="text-[11px] text-[#8b949e]">Files Changed</span>
              <div className="text-xl font-bold text-white mt-1">{data.pr_summary.files}</div>
            </div>

            <div className="bg-[#0d1117] p-3 rounded-lg border border-[#30363d]">
              <span className="text-[11px] text-[#8b949e]">Total Changes</span>
              <div className="text-xl font-bold text-white mt-1">+{data.pr_summary.total_changes}</div>
            </div>
          </div>

          <div className="bg-[#0d1117] p-3 rounded-lg border border-[#30363d] flex items-center justify-between">
            <span className="text-xs text-[#8b949e]">Lines Modified</span>
            <div className="flex items-center space-x-2 font-mono text-xs font-semibold">
              <span className="text-[#3fb950] flex items-center"><Plus className="w-3 h-3" />{data.pr_summary.additions}</span>
              <span className="text-[#f85149] flex items-center"><Minus className="w-3 h-3" />{data.pr_summary.deletions}</span>
            </div>
          </div>
        </div>

        {/* Section 2: Model Decision Breakdown */}
        <div className="bg-[#161b22] border border-[#30363d] rounded-xl p-5 shadow-lg flex flex-col justify-between space-y-4">
          <div className="flex items-center space-x-2 border-b border-[#30363d] pb-3">
            <TrendingUp className="w-5 h-5 text-[#3fb950]" />
            <h3 className="font-semibold text-sm text-white">Model Decision</h3>
          </div>

          <div className="text-center py-2 space-y-2">
            <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full text-xs font-bold bg-[#0d1117] border border-[#30363d] text-white">
              {isMerged ? <CheckCircle2 className="w-4 h-4 text-[#3fb950]" /> : <XCircle className="w-4 h-4 text-[#f85149]" />}
              <span>{data.model_decision.prediction}</span>
            </div>
            
            {/* Progress Confidence Bar */}
            <div className="w-full bg-[#0d1117] rounded-full h-3 border border-[#30363d] overflow-hidden p-0.5">
              <div 
                className={`h-full rounded-full transition-all duration-700 ${isMerged ? 'bg-[#238636]' : 'bg-[#da3633]'}`} 
                style={{ width: `${confidence}%` }}
              ></div>
            </div>
            <div className="text-xs text-[#8b949e] font-mono">Confidence Level: {confidence}%</div>
          </div>

          <p className="text-[11px] text-[#8b949e] bg-[#0d1117] p-2.5 rounded-lg border border-[#30363d]">
            Random Forest classifier evaluated 34 AST, CFG, and historical PR dimensions.
          </p>
        </div>

        {/* Section 3: Explainable AI - Why? */}
        <div className="bg-[#161b22] border border-[#30363d] rounded-xl p-5 shadow-lg space-y-4">
          <div className="flex items-center justify-between border-b border-[#30363d] pb-3">
            <div className="flex items-center space-x-2">
              <HelpCircle className="w-5 h-5 text-[#d29922]" />
              <h3 className="font-semibold text-sm text-white">Why? (Feature Drivers)</h3>
            </div>
            <span className="text-[10px] text-[#8b949e] bg-[#0d1117] px-2 py-0.5 rounded border border-[#30363d]">XAI</span>
          </div>

          <div className="space-y-3 text-xs">
            {/* Positive Drivers */}
            <div>
              <span className="text-[#3fb950] font-semibold text-[11px] uppercase tracking-wider block mb-1.5">
                Positive Drivers (+)
              </span>
              <ul className="space-y-1 text-[#c9d1d9]">
                {data.explainability.positive_factors?.map((factor, idx) => (
                  <li key={idx} className="flex items-start space-x-1.5 bg-[#238636]/10 p-1.5 rounded border border-[#238636]/20">
                    <span className="text-[#3fb950] font-bold">✓</span>
                    <span>{factor}</span>
                  </li>
                ))}
              </ul>
            </div>

            {/* Negative Drivers */}
            <div>
              <span className="text-[#f85149] font-semibold text-[11px] uppercase tracking-wider block mb-1.5">
                Penalizing Drivers (-)
              </span>
              <ul className="space-y-1 text-[#c9d1d9]">
                {data.explainability.negative_factors?.map((factor, idx) => (
                  <li key={idx} className="flex items-start space-x-1.5 bg-[#da3633]/10 p-1.5 rounded border border-[#da3633]/20">
                    <span className="text-[#f85149] font-bold">✗</span>
                    <span>{factor}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>

      </div>

      {/* Section 4: LLM Code Review Component */}
      <div className="bg-[#161b22] border border-[#30363d] rounded-xl p-6 shadow-xl space-y-5">
        <div className="flex items-center justify-between border-b border-[#30363d] pb-4">
          <div className="flex items-center space-x-3">
            <div className="bg-[#a371f7]/20 p-2 rounded-lg border border-[#a371f7]/40 text-[#a371f7]">
              <Brain className="w-5 h-5" />
            </div>
            <div>
              <h2 className="font-bold text-base text-white">AI Code Review</h2>
              <p className="text-xs text-[#8b949e]">Powered by LLM Reviewer ({data.ai_review.provider || 'Groq Llama-3.3'})</p>
            </div>
          </div>

          <div className="flex items-center space-x-2">
            <span className="text-xs text-[#8b949e]">Severity:</span>
            <span className={`px-2.5 py-1 rounded-full text-xs font-semibold border ${severityColor}`}>
              {severity}
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {/* Summary & Potential Issues */}
          <div className="space-y-4">
            <div className="bg-[#0d1117] p-4 rounded-xl border border-[#30363d] space-y-2">
              <div className="flex items-center space-x-2 text-white font-semibold text-xs">
                <Sparkles className="w-4 h-4 text-[#58a6ff]" />
                <span>Executive Summary</span>
              </div>
              <p className="text-xs text-[#c9d1d9] leading-relaxed">
                {data.ai_review.summary}
              </p>
            </div>

            <div className="bg-[#0d1117] p-4 rounded-xl border border-[#30363d] space-y-2">
              <div className="flex items-center space-x-2 text-[#f85149] font-semibold text-xs">
                <AlertTriangle className="w-4 h-4" />
                <span>Potential Risks & Issues</span>
              </div>
              <p className="text-xs text-[#c9d1d9] leading-relaxed">
                {data.ai_review.potential_issues}
              </p>
            </div>
          </div>

          {/* Suggested Improvements */}
          <div className="bg-[#0d1117] p-4 rounded-xl border border-[#30363d] flex flex-col justify-between space-y-3">
            <div>
              <div className="flex items-center space-x-2 text-[#3fb950] font-semibold text-xs mb-2">
                <Lightbulb className="w-4 h-4" />
                <span>Suggested Improvements</span>
              </div>
              <p className="text-xs text-[#c9d1d9] leading-relaxed">
                {data.ai_review.suggested_improvements}
              </p>
            </div>

            <div className="pt-3 border-t border-[#30363d] text-[11px] text-[#8b949e]">
              Review generated using automated diff inspection and prompt engineering.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
