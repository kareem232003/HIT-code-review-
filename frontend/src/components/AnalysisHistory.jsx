import React from 'react';
import { History, GitPullRequest, CheckCircle2, XCircle, Clock, ExternalLink } from 'lucide-react';

export default function AnalysisHistory({ history, onSelectHistoryItem }) {
  if (!history || history.length === 0) {
    return (
      <div className="bg-[#161b22] border border-[#30363d] rounded-xl p-8 text-center text-[#8b949e] space-y-2">
        <History className="w-8 h-8 mx-auto opacity-50" />
        <p className="text-sm">No analysis history found in SQLite database.</p>
      </div>
    );
  }

  return (
    <div className="bg-[#161b22] border border-[#30363d] rounded-xl p-6 shadow-xl space-y-4">
      <div className="flex items-center justify-between border-b border-[#30363d] pb-3">
        <div className="flex items-center space-x-2">
          <History className="w-5 h-5 text-[#58a6ff]" />
          <h2 className="font-semibold text-sm text-white">Recent PR Analysis History</h2>
        </div>
        <span className="text-xs text-[#8b949e] font-mono">{history.length} records</span>
      </div>

      <div className="divide-y divide-[#30363d] overflow-x-auto">
        {history.map((item) => {
          const isMerged = item.prediction?.includes('MERGED') && !item.prediction?.includes('UNLIKELY');
          return (
            <div
              key={item.id}
              onClick={() => onSelectHistoryItem && onSelectHistoryItem(item)}
              className="py-3 px-2 flex items-center justify-between hover:bg-[#21262d] rounded-lg cursor-pointer transition-colors"
            >
              <div className="flex items-center space-x-3">
                <div className={`p-1.5 rounded-lg border ${
                  isMerged ? 'bg-[#238636]/10 text-[#3fb950] border-[#238636]/30' : 'bg-[#da3633]/10 text-[#f85149] border-[#da3633]/30'
                }`}>
                  <GitPullRequest className="w-4 h-4" />
                </div>

                <div>
                  <div className="flex items-center space-x-2">
                    <span className="text-xs font-semibold text-white">{item.repo}</span>
                    <span className="text-xs text-[#8b949e] font-mono">#{item.pr_number}</span>
                  </div>
                  <p className="text-xs text-[#8b949e] truncate max-w-xs md:max-w-md">{item.title}</p>
                </div>
              </div>

              <div className="flex items-center space-x-4">
                <div className="text-right">
                  <div className={`text-xs font-bold ${isMerged ? 'text-[#3fb950]' : 'text-[#f85149]'}`}>
                    {item.prediction}
                  </div>
                  <div className="text-[11px] text-[#8b949e]">
                    {(item.probability * 100).toFixed(1)}% prob
                  </div>
                </div>

                <ExternalLink className="w-4 h-4 text-[#484f58] hover:text-[#58a6ff] transition-colors" />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
