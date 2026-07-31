// Content script injected on github.com/*/*/pull/* pages
(function() {
  console.log("CodeReviewAI Extension script loaded on GitHub PR page.");

  // Inject a quick Floating action button on GitHub PR page
  const match = window.location.pathname.match(/\/([^/]+)\/([^/]+)\/pull\/(\d+)/);
  if (!match) return;

  const owner = match[1];
  const repo = match[2];
  const prNum = match[3];

  const btn = document.createElement('button');
  btn.innerText = '⚡ AI PR Analysis';
  btn.style.position = 'fixed';
  btn.style.bottom = '20px';
  btn.style.right = '20px';
  btn.style.zIndex = '9999';
  btn.style.backgroundColor = '#238636';
  btn.style.color = '#fff';
  btn.style.border = '1px solid #30363d';
  btn.style.borderRadius = '8px';
  btn.style.padding = '10px 16px';
  btn.style.fontWeight = 'bold';
  btn.style.cursor = 'pointer';
  btn.style.boxShadow = '0 4px 12px rgba(0,0,0,0.5)';

  btn.addEventListener('click', async () => {
    btn.innerText = 'Analyzing...';
    try {
      const res = await fetch('http://127.0.0.1:8000/api/analyze-pr', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ repo_url: `${owner}/${repo}`, pr_number: parseInt(prNum, 10) })
      });
      const data = await res.json();
      alert(`CodeReviewAI Result:\n\nPrediction: ${data.model_decision.prediction} (${data.model_decision.confidence}%)\n\nAI Summary: ${data.ai_review.summary}\n\nSeverity: ${data.ai_review.severity}`);
    } catch (e) {
      alert("Could not connect to local FastAPI backend (http://127.0.0.1:8000). Ensure backend is running!");
    } finally {
      btn.innerText = '⚡ AI PR Analysis';
    }
  });

  document.body.appendChild(btn);
})();
