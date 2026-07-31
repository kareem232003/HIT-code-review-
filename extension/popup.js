document.addEventListener('DOMContentLoaded', async () => {
  const repoInput = document.getElementById('repo');
  const prInput = document.getElementById('pr_number');
  const btn = document.getElementById('analyze-btn');
  const resultDiv = document.getElementById('result');
  const badge = document.getElementById('prediction-badge');
  const confText = document.getElementById('confidence-text');
  const reviewSummary = document.getElementById('review-summary');

  // Auto-detect current active tab URL if on GitHub
  try {
    if (chrome && chrome.tabs) {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tab && tab.url && tab.url.includes('github.com')) {
        const match = tab.url.match(/github\.com\/([^/]+)\/([^/]+)\/pull\/(\d+)/);
        if (match) {
          repoInput.value = `${match[1]}/${match[2]}`;
          prInput.value = match[3];
        }
      }
    }
  } catch (e) {
    console.log("Could not auto-detect tab URL:", e);
  }

  btn.addEventListener('click', async () => {
    const repo = repoInput.value.trim();
    const prNum = parseInt(prInput.value.trim(), 10);

    if (!repo) return;

    btn.textContent = 'Analyzing...';
    btn.disabled = true;
    resultDiv.style.display = 'none';

    try {
      const response = await fetch('http://127.0.0.1:8000/api/analyze-pr', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ repo_url: repo, pr_number: prNum })
      });

      const data = await response.json();

      const isMerged = data.model_decision.raw_prediction === 'MERGED';
      badge.textContent = data.model_decision.prediction;
      badge.className = `badge ${isMerged ? 'merged' : 'not-merged'}`;
      confText.textContent = `Confidence: ${data.model_decision.confidence}%`;
      reviewSummary.textContent = `Summary: ${data.ai_review.summary || ''}`;

      resultDiv.style.display = 'block';
    } catch (err) {
      alert("Error analyzing PR: " + err.message);
    } finally {
      btn.textContent = 'Analyze PR';
      btn.disabled = false;
    }
  });
});
