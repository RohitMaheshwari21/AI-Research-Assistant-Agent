import React, { useEffect, useRef, useState } from 'react';
import { Activity, ArrowDown, ArrowUpRight, BookOpen, Check, ChevronDown, FileText, FlaskConical, Library, LoaderCircle, Plus, Search, Send, Sparkles, Upload, X } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

const API = import.meta.env.VITE_API_BASE ?? (import.meta.env.DEV ? 'http://localhost:8000' : '');
const suggestions = [
  { icon: Search, label: 'Compare 3 papers', mode: 'compare', text: 'Find three recent open-access papers on RAG evaluation and compare their methods, data, results, and limitations.' },
  { icon: FileText, label: 'Summarize', mode: 'summarize', text: 'Summarize the method, results, and limitations of the papers in my library.' },
  { icon: BookOpen, label: 'Literature review', mode: 'literature_review', text: 'Write a short literature review about LLM research agents.' },
];

function authorizationHeader(password) {
  const bytes = new TextEncoder().encode(`researcher:${password}`);
  let binary = '';
  bytes.forEach(byte => { binary += String.fromCharCode(byte); });
  return `Basic ${btoa(binary)}`;
}

function savedAccessCode() {
  try { return sessionStorage.getItem('research-access-code') || ''; } catch { return ''; }
}

function App() {
  const [task, setTask] = useState('');
  const [mode, setMode] = useState('auto');
  const [steps, setSteps] = useState([]);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [papers, setPapers] = useState([]);
  const [addingPapers, setAddingPapers] = useState({});
  const [apiStatus, setApiStatus] = useState('checking');
  const [accessCode, setAccessCode] = useState(savedAccessCode);
  const [accessCodeInput, setAccessCodeInput] = useState('');
  const [loginOpen, setLoginOpen] = useState(false);
  const [loginError, setLoginError] = useState('');
  const [error, setError] = useState('');
  const [toast, setToast] = useState('');
  const fileRef = useRef(null);
  const taskRef = useRef(null);

  async function apiFetch(url, options = {}, password = accessCode) {
    const headers = new Headers(options.headers || {});
    if (password) headers.set('Authorization', authorizationHeader(password));
    const response = await fetch(url, { ...options, headers });
    if (response.status === 401) {
      setApiStatus('locked');
      setLoginOpen(true);
    }
    return response;
  }

  async function refreshPapers() {
    try {
      const r = await apiFetch(`${API}/api/papers`);
      if (r.status === 401) return false;
      if (!r.ok) throw new Error('API unavailable');
      setPapers((await r.json()).papers || []);
      setApiStatus('connected');
      return true;
    } catch { setApiStatus('offline'); return false; }
  }
  async function refreshStatus() {
    try {
      const r = await fetch(`${API}/health`);
      if (!r.ok) throw new Error('API unavailable');
      setApiStatus('connected');
    } catch { setApiStatus('offline'); }
  }
  useEffect(() => {
    refreshPapers();
    refreshStatus();
    const timer = window.setInterval(refreshStatus, 15000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    function onShortcut(event) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setTask(''); setResult(null); setSteps([]);
        taskRef.current?.focus();
      }
    }
    window.addEventListener('keydown', onShortcut);
    return () => window.removeEventListener('keydown', onShortcut);
  }, []);

  async function upload(file) {
    if (!file) return;
    setError(''); setToast(`Indexing ${file.name}…`);
    const body = new FormData(); body.append('file', file);
    try {
      const r = await apiFetch(`${API}/api/papers/upload`, { method: 'POST', body });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || 'Upload failed');
      await refreshPapers(); setToast(`Added ${data.title} · ${data.chunks_added} passages`);
    } catch (e) { setToast(''); setError(e.message); }
    finally { if (fileRef.current) fileRef.current.value = ''; }
  }

  async function addPaper(paper) {
    setAddingPapers(prev => ({ ...prev, [paper.paper_id]: 'adding' }));
    setError('');
    try {
      const response = await apiFetch(`${API}/api/papers/import`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(paper),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not add this paper.');
      setAddingPapers(prev => ({ ...prev, [paper.paper_id]: 'added' }));
      setToast(data.already_indexed ? 'This paper is already in your library.' : `Added ${data.title} · ${data.chunks_added} passages`);
      await refreshPapers();
    } catch (e) {
      setAddingPapers(prev => ({ ...prev, [paper.paper_id]: '' }));
      setError(e.message);
    }
  }

  async function submit(text = task) {
    if (!text.trim() || busy) return;
    setTask(text); setBusy(true); setError(''); setResult(null); setSteps([]);
    try {
      const response = await apiFetch(`${API}/api/tasks/stream`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ task: text.trim(), mode }),
      });
      if (!response.ok || !response.body) throw new Error('Could not connect to the research assistant API.');
      const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = '';
      while (true) {
        const { value, done } = await reader.read(); if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split('\n\n'); buffer = frames.pop() || '';
        for (const frame of frames) {
          const line = frame.split('\n').find(x => x.startsWith('data: ')); if (!line) continue;
          const event = JSON.parse(line.slice(6));
          if (event.type === 'step') setSteps(prev => [...prev, { ...event, state: 'done' }]);
          if (event.type === 'warning') setSteps(prev => [...prev, { ...event, state: 'warning' }]);
          if (event.type === 'error') throw new Error(event.message);
          if (event.type === 'result') { setResult(event); setSteps(prev => [...prev, { message: 'Response ready', state: 'done' }]); }
        }
      }
    } catch (e) { setError(e.message); }
    finally { setBusy(false); refreshPapers(); }
  }

  async function unlockWorkspace(event) {
    event.preventDefault();
    setLoginError('');
    try {
      const response = await apiFetch(`${API}/api/papers`, {}, accessCodeInput);
      if (!response.ok) {
        setLoginError(response.status === 401 ? 'That access code did not match. Try again.' : 'The research service is not available yet.');
        return;
      }
      try { sessionStorage.setItem('research-access-code', accessCodeInput); } catch { /* The access code remains in memory for this page. */ }
      setAccessCode(accessCodeInput);
      setPapers((await response.json()).papers || []);
      setApiStatus('connected');
      setLoginOpen(false);
      setAccessCodeInput('');
    } catch { setLoginError('Could not reach the research service. Try again in a moment.'); }
  }

  return <div className="shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><BookOpen size={18} strokeWidth={2.1} /></div><span>AI Research<br/>Assistant Agent</span></div>
      <button className="new-task" onClick={() => { setTask(''); setResult(null); setSteps([]); taskRef.current?.focus(); }}><Plus size={16} /> New research task <span>Ctrl K</span></button>
      <div className="side-label">WORKSPACE</div>
      <div className="nav-item active"><Sparkles size={16} /> Research assistant</div>
      <button className="nav-item" onClick={() => document.getElementById('paper-library')?.scrollIntoView({ behavior: 'smooth' })}><Library size={16} /> Paper library <span className="count">{papers.length}</span></button>
      <div className="side-label library-label" id="library">YOUR LIBRARY <button title="Add PDF" onClick={() => fileRef.current?.click()}><Plus size={14} /></button></div>
      <div className="paper-list">
        {papers.length ? papers.map(p => <div className="paper-row" key={p.paper_id}><span className="paper-dot"/><span title={p.title}>{p.title}</span><small>{p.year || 'PDF'}</small></div>) : <div className="library-empty">Your indexed papers<br/>will show up here.</div>}
      </div>
      <div className="sidebar-bottom"><div className="avatar">RM</div><div className="profile"><strong>Rohit Maheshwari</strong><small>Student workspace</small></div><button className="more"><ChevronDown size={15}/></button></div>
    </aside>

    <main className="main">
      <header className="topbar"><div className="crumb">AI Research Assistant Agent <span>/</span> <b>Workspace</b></div><div className="top-actions"><button className="library-link" onClick={() => document.getElementById('paper-library')?.scrollIntoView({ behavior: 'smooth' })}><Library size={16}/> Papers <span>{papers.length}</span></button><span className={`system-status ${apiStatus}`} role="status"><i/> {apiStatus === 'connected' ? 'Connected' : apiStatus === 'offline' ? 'API offline' : apiStatus === 'locked' ? 'Access code required' : 'Connecting'}</span><button className="icon-button" title="Go to activity" aria-label="Go to activity" onClick={() => document.querySelector('.activity-card')?.scrollIntoView({ behavior: 'smooth' })}><Activity size={17}/></button></div></header>
      <section className="content">
        <div className="eyebrow"><span className="eyebrow-line"/> YOUR RESEARCH WORKSPACE</div>
        <h1 aria-label="AI Research Assistant Agent with Retrieval Augmented Analysis for Automated Literature Review">AI Research<br/><em>Assistant Agent</em></h1>
        <div className="project-subtitle">with Retrieval Augmented Analysis for Automated Literature Review</div>
        <p className="subhead">Search research papers, ask questions about your PDFs, and get clear answers with page citations.</p>

        {!result && !steps.length && <section className="getting-started" aria-labelledby="getting-started-title"><div className="getting-started-heading"><span className="guide-icon"><BookOpen size={17}/></span><div><h2 id="getting-started-title">A simple way to get started</h2><p>You can come back anytime. These steps will be here when you need them.</p></div></div><ol className="guide-steps"><li><span>1</span><div><strong>Choose a task</strong><small>Ask a question, find papers, summarize, compare, or draft a literature review.</small></div></li><li><span>2</span><div><strong>Add your sources</strong><small>Upload a research PDF or find an open-access paper, then add it to your library.</small></div></li><li><span>3</span><div><strong>Read and check the answer</strong><small>Open “Retrieved sources” to see the paper passages and page numbers behind the answer.</small></div></li></ol></section>}

        <div className="composer-wrap">
          <div className="composer"><label className="visually-hidden" htmlFor="research-task">Your research task</label><textarea id="research-task" ref={taskRef} value={task} onChange={e => setTask(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit(); } }} placeholder="For example: Summarize the method and limitations of Attention Is All You Need" rows={3} aria-describedby="task-help"/><div id="task-help" className="task-help">Write what you want to learn. Press Enter to start or Shift + Enter for a new line.</div>
            <div className="composer-footer"><div className="composer-tools"><button className="attach-btn" onClick={() => fileRef.current?.click()}><Upload size={15}/><span>Upload paper</span></button><span className="tool-divider"/><label className="mode-btn"><FlaskConical size={14}/><select className="mode-select" value={mode} onChange={e => setMode(e.target.value)} aria-label="Research task mode"><option value="auto">Auto mode</option><option value="answer">Answer from library</option><option value="search">Search papers</option><option value="summarize">Summarize papers</option><option value="compare">Compare papers</option><option value="literature_review">Literature review</option></select><ChevronDown size={13}/></label><span className="tool-hint">Grounded in your sources</span></div><button className="send-btn" aria-label="Send research task" disabled={!task.trim() || busy} onClick={() => submit()}>{busy ? <LoaderCircle className="spin" size={17}/> : <ArrowUpRight size={17}/>}</button></div>
          </div>
          <input ref={fileRef} type="file" accept="application/pdf,.pdf" hidden onChange={e => upload(e.target.files?.[0])}/>
          {apiStatus === 'offline' && <div className="connection-help" role="alert"><strong>The research service is not running.</strong><span>Start the project services first, then refresh this page. Your papers and questions will work once the API shows “Connected”.</span><button onClick={refreshStatus}>Try again</button></div>}
          {toast && <div className="toast"><Check size={14}/>{toast}<button onClick={() => setToast('')}><X size={13}/></button></div>}
        </div>

        {!result && !steps.length && <><div className="suggestion-label">TRY A SAMPLE REQUEST</div><div className="suggestion-row">{suggestions.map(({icon: Icon,label,text,mode: suggestionMode}) => <button key={label} className="suggestion" onClick={() => { setTask(text); setMode(suggestionMode); taskRef.current?.focus(); }}><span className="suggestion-icon"><Icon size={17}/></span><span><strong>{label}</strong><small>{text}</small></span><ArrowUpRight className="suggestion-arrow" size={15}/></button>)}</div></>}

        {(busy || steps.length > 0) && <section className="activity-card"><div className="card-heading"><div><span className="card-kicker">AGENT ACTIVITY</span><h2>{busy ? 'Working through your request' : 'Research steps'}</h2></div>{busy && <span className="running"><i/> RUNNING</span>}</div><div className="steps">{steps.map((s,i) => <div className={`step ${s.state}`} key={i}><span className="step-icon">{s.state === 'warning' ? '!' : <Check size={12}/>}</span><span>{s.message}</span><small>{s.step || (s.state === 'warning' ? 'NOTICE' : 'DONE')}</small></div>)}{busy && <div className="step current"><span className="step-pulse"/><span>Agent is gathering evidence and preparing a response</span><small>IN PROGRESS</small></div>}</div></section>}

        {error && <div className="error-box"><strong>Something needs attention</strong><span>{error}</span></div>}
        {result && <section className="answer-card"><div className="answer-head"><div><span className="card-kicker">RESEARCH RESPONSE</span><h2>{result.mode?.replaceAll('_',' ') || 'Answer'}</h2></div><span className={`answer-status ${result.status}`}>{result.mode === 'search' ? 'Search complete' : result.status === 'fallback' ? 'Evidence fallback' : result.status === 'no_evidence' ? 'More sources needed' : result.status === 'low_confidence' ? 'Check the evidence' : 'Evidence grounded'}</span></div><div className="markdown-answer"><ReactMarkdown remarkPlugins={[remarkGfm]}>{result.answer || ''}</ReactMarkdown></div>{result.evidence?.length > 0 && <details className="sources"><summary><span><FileText size={16}/> Retrieved sources</span><span>{result.evidence.length} passages <ChevronDown size={14}/></span></summary><div className="source-list">{result.evidence.map((x,i)=><div className="source" key={i}><strong>[{i + 1}] {x.metadata?.title}</strong><small>Page {x.metadata?.page} · Source passage</small><p>{x.text}</p></div>)}</div></details>}{result.papers?.length > 0 && <div className="search-results"><span className="card-kicker">PAPERS FOUND</span>{result.papers.map(p=><div className="search-paper" key={p.paper_id}><a href={p.url} target="_blank" rel="noreferrer"><span><strong>{p.title}</strong><small>{p.authors?.slice(0,3).join(', ')} · {p.year || 'n.d.'}</small></span><ArrowDown size={14}/></a><button disabled={!p.pdf_url || addingPapers[p.paper_id] === 'adding' || addingPapers[p.paper_id] === 'added'} onClick={() => addPaper(p)}>{addingPapers[p.paper_id] === 'adding' ? 'Adding…' : addingPapers[p.paper_id] === 'added' ? 'Added to library' : p.pdf_url ? 'Add to library' : 'PDF unavailable'}</button></div>)}</div>}<button className="followup" onClick={() => { taskRef.current?.focus(); document.querySelector('.composer-wrap')?.scrollIntoView({behavior:'smooth'}); }}><Send size={14}/> Ask a follow-up question</button></section>}

        <section className="library-card" id="paper-library"><div className="library-card-head"><div><span className="card-kicker">YOUR SOURCES</span><h2>Paper library</h2><p>Uploaded or indexed papers available for summaries, comparisons, and cited answers.</p></div><button className="upload-library" onClick={() => fileRef.current?.click()}><Upload size={16}/> Add a PDF</button></div>{papers.length ? <ul>{papers.map(p => <li key={p.paper_id}><span className="paper-dot"/><span className="library-paper-title">{p.title}</span><small>{p.year || 'PDF'} · {p.chunks || 0} passages</small></li>)}</ul> : <div className="library-card-empty">No papers have been added yet. Upload a PDF or use “Find papers” to add open-access research.</div>}</section>

        <footer><span><span className="footer-dot"/> Your sources stay in your workspace</span><span>AI responses can be imperfect. Verify important claims.</span></footer>
      </section>
    </main>
    {loginOpen && <div className="access-overlay"><form className="access-dialog" role="dialog" aria-modal="true" aria-labelledby="access-title" onSubmit={unlockWorkspace}><div className="guide-icon"><BookOpen size={18}/></div><h2 id="access-title">Welcome to the research workspace</h2><p>This demo is protected. Enter the access code shared by its owner to continue.</p><label htmlFor="access-code">Workspace access code</label><input id="access-code" type="password" autoComplete="current-password" value={accessCodeInput} onChange={event => setAccessCodeInput(event.target.value)} required autoFocus />{loginError && <div className="login-error" role="alert">{loginError}</div>}<button type="submit">Open workspace</button></form></div>}
  </div>;
}

export default App;
