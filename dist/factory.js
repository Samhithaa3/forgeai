const $ = (id) => document.getElementById(id);
const artifactNames = {
  requirements: 'Extracted requirements',
  definition: 'Generated agent definition',
  scorecards: 'Evaluation scorecards',
  report: 'Evaluation report',
};
const completed = new Set(['complete', 'completed', 'succeeded', 'success']);
const failed = new Set(['failed', 'error', 'canceled', 'cancelled']);
const documents = new Map();
let activeRun;
let chatRequest;
let currentStage;
let passageIndex;
let exchangeCount = 0;

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function label(key) {
  const words = String(key).replace(/[_-]/g, ' ');
  return words.charAt(0).toUpperCase() + words.slice(1);
}

async function request(path, payload, signal) {
  const options = { signal };
  if (payload !== undefined) {
    options.method = 'POST';
    options.headers = { 'Content-Type': 'application/json' };
    options.body = JSON.stringify(payload);
  }
  const response = await fetch(path, options);
  if (!response.headers.get('content-type')?.includes('json')) {
    throw new Error('The factory API is unavailable. Open this page through the ForgeAI local server.');
  }
  const result = await response.json();
  if (!response.ok) throw new Error(result.error?.message || result.error || result.message || `Request failed (${response.status}).`);
  return result;
}

function error(message = '') {
  $('error').textContent = message;
  $('error').hidden = !message;
}

function renderSources() {
  $('sources').replaceChildren();
  for (const [name, text] of documents) {
    const row = element('li', `${name} · ${text.length.toLocaleString()} characters`);
    const remove = element('button', 'Remove');
    remove.type = 'button';
    remove.setAttribute('aria-label', `Remove ${name}`);
    remove.addEventListener('click', () => {
      documents.delete(name);
      renderSources();
    });
    row.append(remove);
    $('sources').append(row);
  }
  $('inputs-empty').hidden = documents.size > 0;
}

function renderValue(value) {
  if (Array.isArray(value)) {
    if (!value.length) return element('span', 'None', 'quiet');
    const list = element('ul', undefined, 'data-list');
    for (const item of value) {
      const row = element('li');
      row.append(renderValue(item));
      list.append(row);
    }
    return list;
  }
  if (value && typeof value === 'object') {
    const fields = element('dl', undefined, 'data-map');
    for (const [key, data] of Object.entries(value)) {
      const pair = element('div');
      const detail = element('dd');
      detail.append(renderValue(data));
      pair.append(element('dt', label(key)), detail);
      fields.append(pair);
    }
    return fields;
  }
  return element('div', value == null ? '—' : String(value), 'data-text');
}

function renderReport(report) {
  const body = element('div', undefined, 'report');
  let table;
  let list;
  for (const raw of report.split('\n')) {
    const line = raw.trim();
    if (!line.startsWith('|')) table = undefined;
    if (!line.startsWith('- ')) list = undefined;
    if (!line) continue;
    if (line.startsWith('# ')) continue;
    if (line.startsWith('## ')) {
      body.append(element('h3', line.slice(3)));
    } else if (line.startsWith('|')) {
      const cells = line.slice(1, -1).split('|').map((cell) => cell.trim());
      if (cells.every((cell) => /^:?-+:?$/.test(cell))) continue;
      const row = element('tr');
      const cellTag = table ? 'td' : 'th';
      if (!table) {
        table = element('table');
        body.append(table);
      }
      for (const cell of cells) row.append(element(cellTag, cell));
      table.append(row);
    } else if (line.startsWith('- ')) {
      if (!list) {
        list = element('ul');
        body.append(list);
      }
      list.append(element('li', line.slice(2)));
    } else {
      body.append(element('p', line));
    }
  }
  return body;
}

function renderArtifacts(artifacts) {
  for (const [key, title] of Object.entries(artifactNames)) {
    const artifact = artifacts?.[key];
    if (artifact == null) continue;
    let panel = $(`artifact-${key}`);
    if (!panel) {
      panel = element('details');
      panel.id = `artifact-${key}`;
      panel.open = key === 'report';
      panel.append(element('summary', title), element('div'));
      $('artifacts').append(panel);
    }
    const signature = JSON.stringify(artifact);
    if (panel.dataset.signature !== signature) {
      const content = key === 'report' && typeof artifact === 'string' ? renderReport(artifact) : renderValue(artifact);
      panel.lastElementChild.replaceChildren(content);
      panel.dataset.signature = signature;
    }
  }
}

function resetRun() {
  chatRequest?.abort();
  activeRun = undefined;
  passageIndex = undefined;
  currentStage = undefined;
  $('run-id').textContent = 'Awaiting build';
  $('stages').replaceChildren();
  $('artifacts').replaceChildren();
  $('conversation').replaceChildren();
  $('chat-hint').hidden = false;
  $('chat-controls').disabled = true;
  $('view-demo').hidden = false;
  $('test-title').textContent = 'Test the generated agent';
  $('chat-hint').textContent = 'Available when the agent is ready.';
}

function updateRun(run) {
  const stage = label(run.stage || run.status);
  const status = String(run.status).toLowerCase();
  $('status').textContent = stage;
  $('run-message').textContent = completed.has(status) ? 'Build completed.' : stage;
  if (stage !== currentStage) {
    $('stages').append(element('li', stage));
    currentStage = stage;
  }
  renderArtifacts(run.artifacts);
  if (failed.has(status)) {
    throw new Error(run.error?.message || run.error || `Build ${status}.`);
  }
  return completed.has(status);
}

async function inspectRun(id) {
  $('run-id').textContent = id;
  let finished = false;
  let run;
  while (!finished) {
    run = await request(`/api/runs/${encodeURIComponent(id)}`);
    finished = updateRun(run);
    if (!finished) await new Promise((resolve) => setTimeout(resolve, 850));
  }
  activeRun = id;
  const workshop = id === 'demo-parts';
  $('test-title').textContent = workshop ? 'Workshop spare parts' :
    (run.artifacts?.definition?.name || 'Test the generated agent');
  $('view-demo').hidden = workshop;
  $('question').value = workshop ? 'What is the total cost of 3 packs at $21 each?' : '';
  if (workshop) $('run-message').textContent = 'Prebuilt workshop agent ready to use.';
  $('chat-hint').hidden = true;
  $('chat-controls').disabled = false;
}

async function withBuildControls(action, buildingMessage, reset = false) {
  $('build-controls').disabled = true;
  error();
  $('view-demo').disabled = true;
  if (reset) resetRun();
  const previousStatus = $('status').textContent;
  $('status').textContent = buildingMessage;
  try {
    await action();
    if (!reset) $('status').textContent = previousStatus;
  } catch (problem) {
    $('status').textContent = reset ? 'Run unavailable' : previousStatus;
    if (reset) $('run-message').textContent = 'Could not complete the run.';
    error(problem.message);
  } finally {
    $('build-controls').disabled = false;
    $('view-demo').disabled = false;
  }
}

$('files').addEventListener('change', (event) => {
  const files = Array.from(event.target.files);
  event.target.value = '';
  if (!files.length) return;
  void withBuildControls(async () => {
    const added = await Promise.all(files.map(async (file) => [file.name, await file.text()]));
    for (const [name, text] of added) documents.set(name, text);
    renderSources();
  }, 'Reading source documents');
});

async function loadEquipment() {
  const inputs = await request('/api/demos/equipment');
  $('brief').value = inputs.brief;
  documents.clear();
  for (const file of inputs.documents) documents.set(file.name, file.text);
  renderSources();
}

$('load-demo').addEventListener('click', () => {
  void withBuildControls(loadEquipment, 'Loading equipment inputs');
});

$('view-demo').addEventListener('click', () => {
  void withBuildControls(() => inspectRun('demo-parts'), 'Opening workshop agent', true);
});

void withBuildControls(async () => {
  const results = await Promise.allSettled([inspectRun('demo-parts'), loadEquipment()]);
  const failed = results.find((result) => result.status === 'rejected');
  if (failed) error(failed.reason.message);
}, 'Opening workshop agent', true);

$('build').addEventListener('submit', (event) => {
  event.preventDefault();
  const brief = $('brief').value.trim();
  if (!brief || !documents.size) {
    error('Enter an agent brief and add at least one source document.');
    return;
  }
  void withBuildControls(async () => {
    const run = await request('/api/build', {
      brief,
      documents: Array.from(documents, ([name, text]) => ({ name, text })),
    });
    if (!run.id) throw new Error('The factory API did not return a run ID.');
    await inspectRun(run.id);
  }, 'Starting build', true);
});

function addChatDetails(exchange, title, data) {
  if (!data || (Array.isArray(data) && !data.length)) return;
  const details = element('details');
  details.append(element('summary', title), renderValue(data));
  exchange.append(details);
}

async function addEvidence(exchange, result, id, signal) {
  const citations = result.citations || [];
  const retrieved = result.retrieved || [];
  const ids = [...new Set([...citations, ...retrieved])];
  if (!ids.length) return;
  try {
    if (!passageIndex) {
      const passages = await request(`/api/runs/${encodeURIComponent(id)}/passages`, undefined, signal);
      signal.throwIfAborted();
      passageIndex = new Map(passages.map((passage) => [passage.id, passage]));
    }
  } catch (problem) {
    if (problem.name === 'AbortError') return;
    exchange.append(element('p', `Source excerpts unavailable. ${problem.message}`, 'quiet'));
    addChatDetails(exchange, 'Citations', citations);
    addChatDetails(exchange, 'Retrieved evidence', retrieved);
    return;
  }

  const evidence = element('details', undefined, 'evidence-list');
  evidence.append(element('summary', 'Retrieved evidence'));
  const anchors = new Map();
  for (const [index, sourceId] of ids.entries()) {
    const passage = passageIndex.get(sourceId);
    if (!passage) continue;
    const excerpt = element('section', undefined, 'evidence');
    excerpt.id = `source-${exchangeCount}-${index + 1}`;
    excerpt.tabIndex = -1;
    excerpt.append(element('strong', sourceId), element('p', passage.text, 'data-text'));
    anchors.set(sourceId, excerpt);
    evidence.append(excerpt);
  }
  if (citations.length) {
    const citationList = element('ul', undefined, 'citations');
    for (const sourceId of citations) {
      const row = element('li');
      const excerpt = anchors.get(sourceId);
      if (excerpt) {
        const link = element('a', sourceId);
        link.href = `#${excerpt.id}`;
        link.addEventListener('click', () => {
          evidence.open = true;
          excerpt.focus({preventScroll: true});
        });
        row.append(link);
      } else {
        row.textContent = sourceId;
      }
      citationList.append(row);
    }
    exchange.append(element('strong', 'Citations'), citationList);
  }
  if (anchors.size) exchange.append(evidence);
  const unresolved = retrieved.filter((sourceId) => !anchors.has(sourceId));
  addChatDetails(exchange, 'Other retrieved evidence', unresolved);
}

$('chat').addEventListener('submit', async (event) => {
  event.preventDefault();
  const question = $('question').value.trim();
  if (!activeRun || !question) return;
  $('chat-controls').disabled = true;
  error();
  const controller = new AbortController();
  chatRequest = controller;
  const id = activeRun;
  exchangeCount += 1;
  const exchange = element('article', undefined, 'exchange');
  exchange.append(element('strong', question));
  const answer = element('p', 'Waiting for the agent…', 'data-text');
  exchange.append(answer);
  $('conversation').append(exchange);
  try {
    const result = await request(`/api/runs/${encodeURIComponent(id)}/chat`, { question }, controller.signal);
    answer.textContent = result.answer;
    if (result.refused) {
      const refusal = element('p', 'Agent declined this request', 'failure');
      answer.before(refusal);
    }
    await addEvidence(exchange, result, id, controller.signal);
    addChatDetails(exchange, 'Tools used', result.tools_used);
    if (!controller.signal.aborted) $('question').value = '';
  } catch (problem) {
    if (problem.name !== 'AbortError') {
      answer.textContent = problem.message;
      answer.classList.add('failure');
    }
  } finally {
    if (chatRequest === controller) {
      chatRequest = undefined;
      $('chat-controls').disabled = !activeRun;
    }
  }
});
