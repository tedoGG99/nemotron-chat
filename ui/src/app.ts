import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from '@modelcontextprotocol/ext-apps';

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  reasoning?: string;
  model?: string;
  backend?: string;
  latencyMs?: number;
  tokens?: { prompt?: number; completion?: number; total?: number };
  createdAt?: string;
}

interface ConversationSummary {
  id: string;
  title: string;
  updatedAt?: string;
  messageCount: number;
  systemPrompt?: string;
}

interface Conversation extends ConversationSummary {
  messages: Message[];
}

interface JobInfoState {
  id: string;
  url: string;
  flavor?: string;
  timeout?: string;
  exposePublic?: boolean;
  modelRepo?: string;
  stage?: string;
  ready?: boolean;
  elapsedMinutes?: number;
  estimatedCostUsd?: number;
  ratePerHour?: number;
  message?: string;
}

interface AppState {
  hfTokenPresent: boolean;
  mode: 'router' | 'job';
  routerModel: string;
  temperature: number;
  maxTokens: number;
  jobConfig: {
    flavor: string;
    timeout: string;
    exposePublic: boolean;
    image: string;
    modelRepo: string;
    bucket: string;
  };
  activeJob: JobInfoState | null;
  runningJobs?: JobInfoState[];
  flavorRates: Record<string, number>;
  routerModels: Array<{ id: string; label: string }>;
  conversations: ConversationSummary[];
  activeConversationId: string;
  activeConversation: Conversation;
  error?: string;
}

const el = <T extends HTMLElement>(id: string): T => {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing element #${id}`);
  return node as T;
};

const modeRouterBtn = el<HTMLButtonElement>('mode-router');
const modeJobBtn = el<HTMLButtonElement>('mode-job');
const convSelect = el<HTMLSelectElement>('conv-select');
const btnNewConv = el<HTMLButtonElement>('btn-new-conv');
const btnClearConv = el<HTMLButtonElement>('btn-clear-conv');
const btnDeleteConv = el<HTMLButtonElement>('btn-delete-conv');
const btnSettings = el<HTMLButtonElement>('btn-settings');

const routerBar = el<HTMLElement>('backend-router-bar');
const routerModelSelect = el<HTMLSelectElement>('router-model-select');
const btnRefreshModels = el<HTMLButtonElement>('btn-refresh-models');
const routerModelCustom = el<HTMLInputElement>('router-model-custom');
const btnApplyCustomModel = el<HTMLButtonElement>('btn-apply-custom-model');

const jobBar = el<HTMLElement>('backend-job-bar');
const jobFlavorSelect = el<HTMLSelectElement>('job-flavor-select');
const btnStartJob = el<HTMLButtonElement>('btn-start-job');
const btnStopJob = el<HTMLButtonElement>('btn-stop-job');
const btnRefreshJob = el<HTMLButtonElement>('btn-refresh-job');
const jobStatusPill = el<HTMLElement>('job-status-pill');
const jobCostText = el<HTMLElement>('job-cost-text');
const btnOpenJobUi = el<HTMLButtonElement>('btn-open-job-ui');
const runningJobsRow = el<HTMLElement>('running-jobs-row');
const attachRunningSelect = el<HTMLSelectElement>('attach-running-select');
const btnAttachSelected = el<HTMLButtonElement>('btn-attach-selected');

const tokenWarning = el<HTMLElement>('token-warning');
const errorBanner = el<HTMLElement>('error-banner');
const errorText = el<HTMLElement>('error-text');
const btnDismissError = el<HTMLButtonElement>('btn-dismiss-error');

const settingsDrawer = el<HTMLElement>('settings-drawer');
const btnCloseSettings = el<HTMLButtonElement>('btn-close-settings');
const setSystemPrompt = el<HTMLTextAreaElement>('set-system-prompt');
const setTemperature = el<HTMLInputElement>('set-temperature');
const setMaxTokens = el<HTMLInputElement>('set-max-tokens');
const setJobModelRepo = el<HTMLInputElement>('set-job-model-repo');
const setJobBucket = el<HTMLInputElement>('set-job-bucket');
const setJobImage = el<HTMLInputElement>('set-job-image');
const setJobTimeout = el<HTMLSelectElement>('set-job-timeout');
const setExposePublic = el<HTMLInputElement>('set-expose-public');
const setAttachJobId = el<HTMLInputElement>('set-attach-job-id');
const btnAttachJobId = el<HTMLButtonElement>('btn-attach-job-id');
const btnSaveSettings = el<HTMLButtonElement>('btn-save-settings');

const chatMessages = el<HTMLElement>('chat-messages');
const promptInput = el<HTMLTextAreaElement>('prompt-input');
const btnSend = el<HTMLButtonElement>('btn-send');
const composerHint = el<HTMLElement>('composer-hint');

let state: AppState | null = null;
let isSending = false;
let isJobBusy = false;
let canSendToHost = false;
let initialResultSeen = false;
let pollTimer: number | null = null;
let pollIntervalMs = 0;

const app = new App({ name: 'Nemotron Chat', version: '1.0.0' }, {});

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function renderInline(escaped: string): string {
  let out = escaped;
  out = out.replace(/`([^`]+)`/g, '<code>$1</code>');
  out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  out = out.replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
  out = out.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
  );
  return out;
}

function renderTextBlocks(raw: string): string {
  const lines = escapeHtml(raw).split('\n');
  const html: string[] = [];
  let para: string[] = [];
  let listType: 'ul' | 'ol' | null = null;

  const flushPara = () => {
    if (para.length) {
      html.push(`<p>${para.join('<br/>')}</p>`);
      para = [];
    }
  };
  const closeList = () => {
    if (listType) {
      html.push(`</${listType}>`);
      listType = null;
    }
  };

  for (const line of lines) {
    const ulMatch = /^\s*[-*]\s+(.+)$/.exec(line);
    const olMatch = /^\s*\d+\.\s+(.+)$/.exec(line);
    if (ulMatch) {
      flushPara();
      if (listType !== 'ul') {
        closeList();
        listType = 'ul';
        html.push('<ul>');
      }
      html.push(`<li>${renderInline(ulMatch[1])}</li>`);
    } else if (olMatch) {
      flushPara();
      if (listType !== 'ol') {
        closeList();
        listType = 'ol';
        html.push('<ol>');
      }
      html.push(`<li>${renderInline(olMatch[1])}</li>`);
    } else if (!line.trim()) {
      flushPara();
      closeList();
    } else {
      closeList();
      para.push(renderInline(line));
    }
  }
  flushPara();
  closeList();
  return html.join('');
}

function renderMarkdown(container: HTMLElement, raw: string): void {
  const fence = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  let last = 0;
  let match: RegExpExecArray | null;
  container.innerHTML = '';

  while ((match = fence.exec(raw)) !== null) {
    if (match.index > last) {
      const part = document.createElement('div');
      part.innerHTML = renderTextBlocks(raw.slice(last, match.index));
      container.appendChild(part);
    }
    const lang = match[1] || 'code';
    const code = match[2];
    const block = document.createElement('div');
    block.className = 'code-block';

    const head = document.createElement('div');
    head.className = 'code-head';
    const langSpan = document.createElement('span');
    langSpan.textContent = lang;
    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'btn btn-sm';
    copyBtn.textContent = 'Copy';
    copyBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(code);
        copyBtn.textContent = 'Copied';
        setTimeout(() => {
          copyBtn.textContent = 'Copy';
        }, 1400);
      } catch {
        copyBtn.textContent = 'Failed';
      }
    });
    head.appendChild(langSpan);
    head.appendChild(copyBtn);

    const pre = document.createElement('pre');
    const codeEl = document.createElement('code');
    codeEl.textContent = code;
    pre.appendChild(codeEl);

    block.appendChild(head);
    block.appendChild(pre);
    container.appendChild(block);

    last = match.index + match[0].length;
  }

  if (last < raw.length) {
    const part = document.createElement('div');
    part.innerHTML = renderTextBlocks(raw.slice(last));
    container.appendChild(part);
  }
}

function showError(msg: string | null): void {
  if (!msg) {
    errorBanner.classList.add('hidden');
    errorText.textContent = '';
    return;
  }
  errorText.textContent = msg;
  errorBanner.classList.remove('hidden');
}

function stopPolling(): void {
  if (pollTimer !== null) {
    window.clearInterval(pollTimer);
    pollTimer = null;
    pollIntervalMs = 0;
  }
}

function updatePolling(): void {
  const job = state?.activeJob;
  const stage = job?.stage;
  let desired = 0;
  if (job && (stage === 'SCHEDULING' || (stage === 'RUNNING' && !job.ready))) {
    desired = 5000;
  } else if (job && stage === 'RUNNING' && job.ready) {
    desired = 30000;
  }
  if (desired === pollIntervalMs) return;
  stopPolling();
  if (desired > 0) {
    pollIntervalMs = desired;
    pollTimer = window.setInterval(async () => {
      try {
        const res = await app.callServerTool({ name: 'nemotron_job_status', arguments: {} });
        if (res.structuredContent) {
          applyState(res.structuredContent as unknown as AppState);
        }
      } catch {
        // Ignore transient poll errors while view transitions
      }
    }, desired);
  }
}

function renderJobBar(s: AppState): void {
  const rates = s.flavorRates || {};
  const currentFlavor = s.jobConfig?.flavor || 'l4x1';
  jobFlavorSelect.innerHTML = '';
  for (const [flv, rate] of Object.entries(rates)) {
    const opt = document.createElement('option');
    opt.value = flv;
    opt.textContent = `${flv} ($${Number(rate).toFixed(2)}/hr)`;
    if (flv === currentFlavor) opt.selected = true;
    jobFlavorSelect.appendChild(opt);
  }

  const job = s.activeJob;
  const stage = job?.stage || 'OFF';
  const isLive = Boolean(job && (stage === 'SCHEDULING' || stage === 'RUNNING'));

  btnStartJob.classList.toggle('hidden', isLive);
  btnStopJob.classList.toggle('hidden', !isLive);
  btnStartJob.disabled = isJobBusy;
  btnStopJob.disabled = isJobBusy;
  jobFlavorSelect.disabled = isLive || isJobBusy;

  jobStatusPill.className = 'pill';
  if (!job || stage === 'OFF' || stage === 'CANCELED' || stage === 'COMPLETED' || stage === 'DELETED') {
    jobStatusPill.classList.add('pill-off');
    jobStatusPill.textContent = job ? `${stage}` : 'OFF';
  } else if (stage === 'ERROR') {
    jobStatusPill.classList.add('pill-err');
    jobStatusPill.textContent = 'ERROR';
  } else if (stage === 'RUNNING' && job.ready) {
    jobStatusPill.classList.add('pill-ok');
    jobStatusPill.textContent = 'READY';
  } else if (stage === 'RUNNING') {
    jobStatusPill.classList.add('pill-warn');
    jobStatusPill.textContent = 'STARTING SERVER';
  } else {
    jobStatusPill.classList.add('pill-warn');
    jobStatusPill.textContent = stage;
  }

  if (job && (job.elapsedMinutes || job.estimatedCostUsd)) {
    jobCostText.textContent = `$${(job.estimatedCostUsd ?? 0).toFixed(3)} · ${job.elapsedMinutes ?? 0} min (${job.id.slice(0, 8)})`;
  } else if (job?.id) {
    jobCostText.textContent = `Job ${job.id.slice(0, 8)}`;
  } else {
    jobCostText.textContent = 'No active GPU job';
  }

  btnOpenJobUi.classList.toggle('hidden', !job?.url || !isLive);

  const running = (s.runningJobs || []).filter((r) => r.id !== job?.id);
  if (running.length > 0 && !isLive) {
    runningJobsRow.classList.remove('hidden');
    attachRunningSelect.innerHTML = '';
    for (const r of running) {
      const opt = document.createElement('option');
      opt.value = r.id;
      opt.textContent = `${r.id.slice(0, 10)} · ${r.flavor || ''} · ${r.stage || ''}`;
      attachRunningSelect.appendChild(opt);
    }
  } else {
    runningJobsRow.classList.add('hidden');
  }
}

function renderSettings(s: AppState): void {
  setSystemPrompt.value = s.activeConversation?.systemPrompt || '';
  setTemperature.value = String(s.temperature ?? 0.6);
  setMaxTokens.value = String(s.maxTokens ?? 4096);
  setJobModelRepo.value = s.jobConfig?.modelRepo || '';
  setJobBucket.value = s.jobConfig?.bucket || '';
  setJobImage.value = s.jobConfig?.image || '';
  setJobTimeout.value = s.jobConfig?.timeout || '2h';
  setExposePublic.checked = Boolean(s.jobConfig?.exposePublic);
}

function renderMessages(s: AppState): void {
  const conv = s.activeConversation;
  const msgs = conv?.messages || [];
  chatMessages.innerHTML = '';

  if (msgs.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    const modeLabel = s.mode === 'router'
      ? `HF Router (${s.routerModel})`
      : s.activeJob?.ready
        ? `HF Job ${s.activeJob.id.slice(0, 8)} (READY)`
        : 'HF Job mode (start or attach a job above)';
    empty.innerHTML = `<h3>NVIDIA Nemotron</h3><p>Active backend: <strong>${escapeHtml(modeLabel)}</strong></p><p>Ask a question below, or switch between HF Router and your private HF GPU Job at the top.</p>`;
    chatMessages.appendChild(empty);
    return;
  }

  for (const m of msgs) {
    const card = document.createElement('article');
    card.className = `msg ${m.role === 'user' ? 'msg-user' : 'msg-assistant'}`;

    const head = document.createElement('div');
    head.className = 'msg-head';
    const who = document.createElement('strong');
    who.textContent = m.role === 'user' ? 'You' : (m.model || 'Nemotron');
    head.appendChild(who);
    if (m.backend) {
      const tag = document.createElement('span');
      tag.textContent = m.backend === 'job' ? 'HF Job' : 'HF Router';
      head.appendChild(tag);
    }
    card.appendChild(head);

    if (m.reasoning) {
      const details = document.createElement('details');
      details.className = 'thinking';
      const summary = document.createElement('summary');
      summary.textContent = 'Thinking';
      const body = document.createElement('div');
      body.className = 'thinking-body';
      body.textContent = m.reasoning;
      details.appendChild(summary);
      details.appendChild(body);
      card.appendChild(details);
    }

    const body = document.createElement('div');
    body.className = 'msg-body';
    if (m.role === 'assistant') {
      renderMarkdown(body, m.content);
    } else {
      body.textContent = m.content;
    }
    card.appendChild(body);

    if (m.role === 'assistant') {
      const foot = document.createElement('div');
      foot.className = 'msg-foot';
      const stats: string[] = [];
      if (typeof m.latencyMs === 'number') stats.push(`${(m.latencyMs / 1000).toFixed(1)}s`);
      if (m.tokens?.total) stats.push(`${m.tokens.total} tok`);
      const statSpan = document.createElement('span');
      statSpan.textContent = stats.join(' · ');
      foot.appendChild(statSpan);

      const actions = document.createElement('div');
      actions.className = 'inline-row';
      const copyReplyBtn = document.createElement('button');
      copyReplyBtn.type = 'button';
      copyReplyBtn.className = 'btn btn-sm';
      copyReplyBtn.textContent = 'Copy';
      copyReplyBtn.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(m.content);
          copyReplyBtn.textContent = 'Copied';
          setTimeout(() => { copyReplyBtn.textContent = 'Copy'; }, 1200);
        } catch {
          // ignore clipboard denial
        }
      });
      actions.appendChild(copyReplyBtn);

      if (canSendToHost) {
        const sendHostBtn = document.createElement('button');
        sendHostBtn.type = 'button';
        sendHostBtn.className = 'btn btn-sm';
        sendHostBtn.textContent = 'Send to Antigravity';
        sendHostBtn.addEventListener('click', async () => {
          sendHostBtn.disabled = true;
          try {
            await app.sendMessage({
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: `Nemotron (${m.model || 'nemotron'}) replied:\n\n${m.content}`,
                },
              ],
            });
            sendHostBtn.textContent = 'Sent';
            setTimeout(() => {
              sendHostBtn.textContent = 'Send to Antigravity';
              sendHostBtn.disabled = false;
            }, 1500);
          } catch (err) {
            showError(`Could not send message to Antigravity: ${String(err)}`);
            sendHostBtn.disabled = false;
          }
        });
        actions.appendChild(sendHostBtn);
      }

      foot.appendChild(actions);
      card.appendChild(foot);
    }

    chatMessages.appendChild(card);
  }

  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function applyState(next: AppState): void {
  state = next;
  tokenWarning.classList.toggle('hidden', Boolean(next.hfTokenPresent));

  modeRouterBtn.classList.toggle('active', next.mode === 'router');
  modeJobBtn.classList.toggle('active', next.mode === 'job');
  routerBar.classList.toggle('hidden', next.mode !== 'router');
  jobBar.classList.toggle('hidden', next.mode !== 'job');

  convSelect.innerHTML = '';
  for (const c of next.conversations || []) {
    const opt = document.createElement('option');
    opt.value = c.id;
    opt.textContent = `${c.title} (${c.messageCount})`;
    if (c.id === next.activeConversationId) opt.selected = true;
    convSelect.appendChild(opt);
  }

  routerModelSelect.innerHTML = '';
  const models = next.routerModels || [];
  let matched = false;
  for (const m of models) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = m.label || m.id;
    if (m.id === next.routerModel) {
      opt.selected = true;
      matched = true;
    }
    routerModelSelect.appendChild(opt);
  }
  if (!matched && next.routerModel) {
    const customOpt = document.createElement('option');
    customOpt.value = next.routerModel;
    customOpt.textContent = `${next.routerModel} (custom)`;
    customOpt.selected = true;
    routerModelSelect.prepend(customOpt);
  }
  routerModelCustom.value = next.routerModel || '';

  renderJobBar(next);
  renderSettings(next);
  renderMessages(next);
  updatePolling();

  if (isSending) {
    composerHint.textContent = 'Waiting for Nemotron...';
  } else if (next.mode === 'job' && (!next.activeJob || next.activeJob.stage !== 'RUNNING' || !next.activeJob.ready)) {
    composerHint.textContent = 'HF Job mode: click Start Job and wait until status is READY.';
  } else {
    composerHint.textContent = '';
  }
  btnSend.disabled = isSending;
}

async function callTool(name: string, args: Record<string, unknown>): Promise<AppState | null> {
  try {
    const res = await app.callServerTool({ name, arguments: args });
    if (res.isError) {
      const msg = (res.content?.[0] && 'text' in res.content[0] ? res.content[0].text : null) || 'Tool call failed.';
      showError(msg);
    } else {
      showError(null);
    }
    if (res.structuredContent) {
      const next = res.structuredContent as unknown as AppState;
      applyState(next);
      return res.isError ? null : next;
    }
    return null;
  } catch (err) {
    showError(String(err));
    return null;
  }
}

async function handleSend(): Promise<void> {
  const text = promptInput.value.trim();
  if (!text || isSending || !state) return;
  isSending = true;
  btnSend.disabled = true;
  composerHint.textContent = 'Waiting for Nemotron...';
  promptInput.value = '';
  autoSizePrompt();

  const updated = await callTool('app_send_message', {
    conversation_id: state.activeConversationId,
    message: text,
    mode: state.mode,
    model: state.mode === 'router' ? state.routerModel : undefined,
  });

  isSending = false;
  btnSend.disabled = false;
  if (!updated) {
    // Restore prompt text so user does not lose their input on backend error
    promptInput.value = text;
    autoSizePrompt();
  }
  if (state) applyState(state);
}

function autoSizePrompt(): void {
  promptInput.style.height = 'auto';
  promptInput.style.height = `${Math.min(150, Math.max(44, promptInput.scrollHeight))}px`;
}

modeRouterBtn.addEventListener('click', () => callTool('app_update_settings', { mode: 'router' }));
modeJobBtn.addEventListener('click', () => callTool('app_update_settings', { mode: 'job' }));

convSelect.addEventListener('change', () => {
  callTool('app_manage_conversation', { action: 'select', conversation_id: convSelect.value });
});
btnNewConv.addEventListener('click', () => {
  callTool('app_manage_conversation', { action: 'new' });
});
btnClearConv.addEventListener('click', () => {
  if (!state) return;
  callTool('app_manage_conversation', { action: 'clear', conversation_id: state.activeConversationId });
});
btnDeleteConv.addEventListener('click', () => {
  if (!state) return;
  callTool('app_manage_conversation', { action: 'delete', conversation_id: state.activeConversationId });
});

btnSettings.addEventListener('click', () => settingsDrawer.classList.toggle('hidden'));
btnCloseSettings.addEventListener('click', () => settingsDrawer.classList.add('hidden'));
btnDismissError.addEventListener('click', () => showError(null));

routerModelSelect.addEventListener('change', () => {
  routerModelCustom.value = routerModelSelect.value;
  callTool('app_update_settings', { router_model: routerModelSelect.value });
});
btnApplyCustomModel.addEventListener('click', () => {
  const val = routerModelCustom.value.trim();
  if (val) callTool('app_update_settings', { router_model: val });
});
btnRefreshModels.addEventListener('click', async () => {
  btnRefreshModels.disabled = true;
  await callTool('app_list_router_models', {});
  btnRefreshModels.disabled = false;
});

btnStartJob.addEventListener('click', async () => {
  isJobBusy = true;
  if (state) renderJobBar(state);
  await callTool('start_nemotron_job', {
    flavor: jobFlavorSelect.value,
  });
  isJobBusy = false;
  if (state) applyState(state);
});

btnStopJob.addEventListener('click', async () => {
  isJobBusy = true;
  if (state) renderJobBar(state);
  await callTool('stop_nemotron_job', {});
  isJobBusy = false;
  if (state) applyState(state);
});

btnRefreshJob.addEventListener('click', () => callTool('nemotron_job_status', {}));
btnAttachSelected.addEventListener('click', () => {
  const jobId = attachRunningSelect.value;
  if (jobId) callTool('app_update_settings', { attach_job_id: jobId });
});
btnOpenJobUi.addEventListener('click', () => {
  if (state?.activeJob?.url) {
    app.openLink({ url: state.activeJob.url });
  }
});

btnSaveSettings.addEventListener('click', async () => {
  if (!state) return;
  await callTool('app_manage_conversation', {
    action: 'update_system',
    conversation_id: state.activeConversationId,
    system_prompt: setSystemPrompt.value,
  });
  await callTool('app_update_settings', {
    temperature: Number(setTemperature.value),
    max_tokens: Number(setMaxTokens.value),
    job_config: {
      modelRepo: setJobModelRepo.value.trim(),
      bucket: setJobBucket.value.trim(),
      image: setJobImage.value.trim(),
      timeout: setJobTimeout.value,
      exposePublic: setExposePublic.checked,
    },
  });
  settingsDrawer.classList.add('hidden');
});

btnAttachJobId.addEventListener('click', async () => {
  const jobId = setAttachJobId.value.trim();
  if (jobId) {
    await callTool('app_update_settings', { attach_job_id: jobId });
    setAttachJobId.value = '';
    settingsDrawer.classList.add('hidden');
  }
});

btnSend.addEventListener('click', handleSend);
promptInput.addEventListener('input', autoSizePrompt);
promptInput.addEventListener('keydown', (e: KeyboardEvent) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    handleSend();
  }
});

// Register handlers BEFORE app.connect() so no initial tool result is missed
app.ontoolinput = () => {
  composerHint.textContent = 'Loading Nemotron Chat...';
};
app.ontoolresult = (result) => {
  initialResultSeen = true;
  if (result.isError) {
    const msg = (result.content?.[0] && 'text' in result.content[0] ? result.content[0].text : null) || 'Tool error.';
    showError(msg);
  }
  if (result.structuredContent) {
    applyState(result.structuredContent as unknown as AppState);
  }
};
app.ontoolcancelled = () => {
  isSending = false;
  isJobBusy = false;
  btnSend.disabled = false;
  composerHint.textContent = 'Cancelled.';
};
app.onhostcontextchanged = (ctx) => {
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
};

async function init(): Promise<void> {
  await app.connect();
  const ctx = app.getHostContext();
  if (ctx?.theme) applyDocumentTheme(ctx.theme);
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
  const caps = app.getHostCapabilities();
  canSendToHost = Boolean(caps?.message);
  if (!initialResultSeen) {
    await callTool('app_get_state', {});
  }
}

init().catch((err) => {
  showError(`Failed to initialize MCP App: ${String(err)}`);
});
