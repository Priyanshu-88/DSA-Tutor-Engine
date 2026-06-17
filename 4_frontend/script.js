// ════════════════════════════════════════
//  DSA-LLM-ENGINE Frontend Script
// ════════════════════════════════════════

mermaid.initialize({
  startOnLoad: false,
  theme: 'dark',
  themeVariables: {
    primaryColor: '#1e2235',
    primaryTextColor: '#e8eaf6',
    primaryBorderColor: '#3d4460',
    lineColor: '#7c6af7',
    background: '#0a0c10',
    mainBkg: '#1a1e2a',
    nodeBorder: '#7c6af7',
    fontSize: '14px'
  },
  flowchart: { curve: 'basis', htmlLabels: true }
});

let lastResult = null;

// ── File Upload ──
const fileDropZone = document.getElementById('fileDropZone');
const fileInput    = document.getElementById('fileInput');
const fileLabel    = document.getElementById('fileLabel');
const fileInfo     = document.getElementById('fileInfo');

fileDropZone.addEventListener('click', () => fileInput.click());
fileDropZone.addEventListener('dragover', (e) => { e.preventDefault(); fileDropZone.classList.add('dragover'); });
fileDropZone.addEventListener('dragleave', () => fileDropZone.classList.remove('dragover'));
fileDropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  fileDropZone.classList.remove('dragover');
  if (e.dataTransfer.files[0]) handleFileSelect(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', (e) => {
  if (e.target.files[0]) handleFileSelect(e.target.files[0]);
});

function handleFileSelect(file) {
  fileLabel.textContent = '📄 ' + file.name;
  fileInfo.textContent  = '✓ ' + file.name + ' (' + (file.size/1024).toFixed(1) + ' KB)';
  fileInfo.classList.remove('hidden');
  showStatus('File loaded: ' + file.name, 'info');
}

// ── Tabs ──
function switchTab(tabName) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(tc => tc.classList.remove('active'));
  document.querySelector('.tab[onclick="switchTab(\'' + tabName + '\')"]').classList.add('active');
  document.getElementById('tab-' + tabName).classList.add('active');
}

// ── Status ──
function showStatus(msg, type) {
  type = type || 'info';
  const el = document.getElementById('statusText');
  el.textContent = msg;
  el.style.color = type === 'error'   ? '#f7935a' :
                   type === 'success' ? '#56d4a0' :
                   type === 'loading' ? '#7c6af7' : '#9ea3be';
}

// ── Loading ──
function setLoading(on) {
  const btn     = document.getElementById('submitBtn');
  const txt     = document.getElementById('submitText');
  const spinner = document.getElementById('submitSpinner');
  btn.disabled  = on;
  txt.classList.toggle('hidden', on);
  spinner.classList.toggle('hidden', !on);
}

// ── Main Submit ──
async function handleSubmit() {
  const problem  = document.getElementById('problemInput').value.trim();
  const approach = document.getElementById('approachInput').value.trim();
  const language = document.getElementById('langSelect').value;
  const apiUrl   = document.getElementById('apiUrl').value.trim() || 'http://localhost:5000/generate';

  if (!problem) {
    showStatus('❌ Please enter a problem statement.', 'error');
    return;
  }

  setLoading(true);
  showStatus('⏳ Generating DSA analysis... please wait 30-60 seconds', 'loading');

  try {
    const res = await fetch(apiUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ problem: problem, approach: approach, language: language })
    });

    const data = await res.json();
    console.log('Response received:', data);

    if (data.error) {
      throw new Error(data.error);
    }

    displayResult(data);

  } catch (err) {
    console.error('Error:', err);
    showStatus('❌ Error: ' + err.message, 'error');
    setLoading(false);
  }
}

// ── Display Result ──
function displayResult(data) {
  lastResult = data;
  const response  = data.response  || '';
  const flowchart = data.flowchart || '';

  console.log('Displaying response of length:', response.length);
  console.log('First 300 chars:', response.substring(0, 300));

  // ── Show response tab ──
  document.getElementById('outputPlaceholder').classList.add('hidden');
  const out = document.getElementById('responseOutput');
  out.classList.remove('hidden');

  // Parse markdown with marked
  try {
    out.innerHTML = marked.parse(response);
  } catch(e) {
    console.error('Marked parse error:', e);
    // Fallback: show as preformatted text
    out.innerHTML = '<pre style="white-space:pre-wrap;color:#e8eaf6;font-size:0.82rem;">' +
                    response.replace(/</g,'&lt;').replace(/>/g,'&gt;') + '</pre>';
  }

  // Syntax highlight
  try {
    out.querySelectorAll('pre code').forEach(b => hljs.highlightElement(b));
  } catch(e) {
    console.error('Highlight error:', e);
  }

  // ── Render flowchart ──
  if (flowchart && flowchart.trim()) {
    renderFlowchart(flowchart);
  }

  // ── Render complexity ──
  renderComplexity(response);

  // ── Update export ──
  document.getElementById('exportPreview').textContent = response.substring(0, 1500);

  setLoading(false);
  showStatus('✅ Analysis complete!', 'success');

  // Switch to response tab
  switchTab('response');
}

// ── Render Flowchart ──
async function renderFlowchart(code) {
  const placeholder = document.getElementById('flowchartPlaceholder');
  const out         = document.getElementById('flowchartOutput');

  placeholder.classList.add('hidden');
  out.classList.remove('hidden');
  out.innerHTML = '';

  try {
    const cleaned = code
      .replace(/```mermaid\n?/g, '')
      .replace(/```\n?/g, '')
      .trim();

    console.log('Rendering mermaid:', cleaned.substring(0, 100));
    const id = 'fc' + Date.now();
    const { svg } = await mermaid.render(id, cleaned);
    out.innerHTML = svg;
  } catch(e) {
    console.error('Mermaid error:', e);
    out.innerHTML = '<pre style="color:#9ea3be;font-size:0.75rem;white-space:pre-wrap;padding:1rem;">' + code + '</pre>';
  }
}

// ── Render Complexity ──
function renderComplexity(text) {
  const out = document.getElementById('complexityOutput');

  const bt = extractComplexity(text, 'Brute Force', 'time')  || 'O(n²)';
  const bs = extractComplexity(text, 'Brute Force', 'space') || 'O(1)';
  const ot = extractComplexity(text, 'Optimal',     'time')  || 'O(n)';
  const os = extractComplexity(text, 'Optimal',     'space') || 'O(n)';

  out.innerHTML =
    '<h3 style="font-size:0.85rem;color:var(--text-secondary);margin-bottom:1rem;">⏱️ Complexity Analysis</h3>' +
    '<div class="complexity-grid">' +
      makeCard('🔨 Brute Force — Time',  bt, false) +
      makeCard('🔨 Brute Force — Space', bs, false) +
      makeCard('⚡ Optimal — Time',      ot, true)  +
      makeCard('⚡ Optimal — Space',     os, true)  +
    '</div>';
}

function extractComplexity(text, approach, type) {
  // Try to find in markdown table
  const rows = text.split('\n');
  for (const row of rows) {
    if (row.toLowerCase().includes(approach.toLowerCase())) {
      const cells = row.split('|').map(c => c.trim()).filter(Boolean);
      if (cells.length >= 3) {
        const val = type === 'time' ? cells[1] : cells[2];
        if (val && val.includes('O(')) return val;
      }
    }
  }
  return null;
}

function makeCard(title, value, isOptimal) {
  const borderStyle = isOptimal ? 'border-color:rgba(86,212,160,0.3)' : '';
  const valColor    = isOptimal ? 'color:var(--accent-green)' : '';
  return '<div class="complexity-card" style="' + borderStyle + '">' +
           '<h4>' + title + '</h4>' +
           '<div class="complexity-val" style="' + valColor + '">' + value + '</div>' +
           '<div class="complexity-label">' + (title.includes('Time') ? 'Time' : 'Space') + ' Complexity</div>' +
         '</div>';
}

// ── Export Functions ──
function exportMarkdown() {
  if (!lastResult) { showStatus('No response to export', 'error'); return; }
  downloadFile(lastResult.response || '', 'dsa_response_' + Date.now() + '.md', 'text/markdown');
  showStatus('✅ Markdown exported!', 'success');
}

function exportJSON() {
  if (!lastResult) { showStatus('No response to export', 'error'); return; }
  downloadFile(JSON.stringify(lastResult, null, 2), 'dsa_export_' + Date.now() + '.json', 'application/json');
  showStatus('✅ JSON exported!', 'success');
}

function copyResponse() {
  if (!lastResult) { showStatus('No response to copy', 'error'); return; }
  navigator.clipboard.writeText(lastResult.response || '').then(function() {
    showStatus('✅ Copied to clipboard!', 'success');
  });
}

function downloadFile(content, filename, mime) {
  const a    = document.createElement('a');
  a.href     = URL.createObjectURL(new Blob([content], { type: mime }));
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}