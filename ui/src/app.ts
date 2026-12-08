import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from '@modelcontextprotocol/ext-apps';

interface AttachmentMeta {
  path: string;
  name: string;
}

interface ToolStep {
  tool: string;
  ok: boolean;
  summary: string;
}

interface AllowedDir {
  path: string;
  writable: boolean;
  source?: 'auto' | 'manual';
}

interface WorkspaceConfig {
  allowedDirs: AllowedDir[];
  activeWorkingDir: string;
  toolsEnabled: boolean;
  requireWriteApproval: boolean;
  autoSyncWorkspace?: boolean;
  autoWorkspaceWritable?: boolean;
  detectedWorkspaces?: string[];
}

interface PendingApproval {
  id: string;
  conversationId: string;
  toolName: string;
  targetPath: string;
  summary: string;
  diff: string;
  arguments: Record<string, unknown>;
}

interface BrowseEntry {
  name: string;
  path: string;
  isDir: boolean;
  writable?: boolean;
  exists?: boolean;
  size?: number;
}

interface BrowseState {
  currentPath: string;
  parentPath: string;
  isRoot: boolean;
  entries: BrowseEntry[];
}

interface PendingTurn {
  conversationId: string;
  userMessage: Message;
  modelLabel: string;
  backend: 'router' | 'job';
}

interface ActiveTurn {
  id: string;
  conversationId: string;
  status: 'running' | 'done' | 'approval' | 'error' | 'canceled';
  statusText: string;
  toolSteps: ToolStep[];
  elapsedSec?: number;
  error?: string | null;
}

interface RestorePromptContext {
  text: string;
  attachments: AttachmentMeta[];
  prevMsgCount: number;
}

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  reasoning?: string;
  model?: string;
  backend?: string;
  latencyMs?: number;
  tokens?: { prompt?: number; completion?: number; total?: number };
  estimatedCostUsd?: number;
  attachments?: AttachmentMeta[];
  toolSteps?: ToolStep[];
  toolWarning?: string;
  createdAt?: string;
}

interface HfCreditBalance {
  type: string;
  balanceUsd: number;
  name?: string | null;
  expiresAt?: string | null;
}

interface HfBillingState {
  available: boolean;
  balanceUsd?: number;
  billingMode?: string;
  balances?: HfCreditBalance[];
  updatedAt?: string;
  error?: string | null;
}

interface RouterModelPricing {
  provider: string;
  inputPer1M: number;
  outputPer1M: number;
}

interface RouterSpendState {
  conversationCostUsd: number;
  conversationTokens: number;
  totalTrackedCostUsd: number;
  totalTrackedTokens: number;
  activeModelPricing?: RouterModelPricing | null;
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
  workspace?: WorkspaceConfig;
  pendingApproval?: PendingApproval | null;
  activeTurn?: ActiveTurn | null;
  activeJob: JobInfoState | null;
  hfBilling?: HfBillingState | null;
  routerSpend?: RouterSpendState;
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
const routerCreditsPill = el<HTMLElement>('router-credits-pill');
const routerCostText = el<HTMLElement>('router-cost-text');
const btnRefreshBilling = el<HTMLButtonElement>('btn-refresh-billing');
const btnOpenBilling = el<HTMLButtonElement>('btn-open-billing');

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

const workspaceDirSelect = el<HTMLSelectElement>('workspace-dir-select');
const btnSyncWorkspace = el<HTMLButtonElement>('btn-sync-workspace');
const btnOpenWsSettings = el<HTMLButtonElement>('btn-open-ws-settings');
const workspaceToolsToggle = el<HTMLInputElement>('workspace-tools-toggle');
const workspaceSettingsSection = el<HTMLElement>('workspace-settings-section');
const allowedDirsList = el<HTMLElement>('allowed-dirs-list');
const setAddDirPath = el<HTMLInputElement>('set-add-dir-path');
const setAddDirRw = el<HTMLInputElement>('set-add-dir-rw');
const btnAddDir = el<HTMLButtonElement>('btn-add-dir');
const setAutoSyncWorkspace = el<HTMLInputElement>('set-auto-sync-workspace');
const setAutoWorkspaceWritable = el<HTMLInputElement>('set-auto-workspace-writable');
const setRequireWriteApproval = el<HTMLInputElement>('set-require-write-approval');

const attachedFilesRow = el<HTMLElement>('attached-files-row');
const filePickerDrawer = el<HTMLElement>('file-picker-drawer');
const btnPickerUp = el<HTMLButtonElement>('btn-picker-up');
const pickerPathLabel = el<HTMLElement>('picker-path-label');
const btnPickerClose = el<HTMLButtonElement>('btn-picker-close');
const pickerEntries = el<HTMLElement>('picker-entries');
const btnAttachFile = el<HTMLButtonElement>('btn-attach-file');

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
let pendingTurn: PendingTurn | null = null;
let pendingThinkingLabel: string | null = null;
let activeTurnId: string | null = null;
let liveTurnStatus = '';
let liveTurnSteps: ToolStep[] = [];
let liveTurnElapsed = 0;
let turnPollTimer: number | null = null;
let attachedFiles: AttachmentMeta[] = [];
let currentBrowse: BrowseState | null = null;
let lastFocusSyncAt = 0;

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

function formatUsd(val: number): string {
  if (!Number.isFinite(val) || val <= 0) return '$0.00';
  if (val < 0.0001) return '<$0.0001';
  if (val < 0.1) return `$${val.toFixed(4)}`;
  if (val < 1) return `$${val.toFixed(3)}`;
  return `$${val.toFixed(2)}`;
}

function renderRouterBar(s: AppState): void {
  const billing = s.hfBilling;
  routerCreditsPill.className = 'pill';
  if (billing?.available && typeof billing.balanceUsd === 'number') {
    routerCreditsPill.classList.add(billing.balanceUsd < 1.0 ? 'pill-warn' : 'pill-ok');
    routerCreditsPill.textContent = `Credits: ${formatUsd(billing.balanceUsd)}`;
    const details = (billing.balances || [])
      .map((b) => `${b.name || b.type}: ${formatUsd(b.balanceUsd)}`)
      .join(', ');
    routerCreditsPill.title = `Billing mode: ${billing.billingMode || 'prepaid'}${details ? ` (${details})` : ''}`;
  } else if (billing && !billing.available) {
    routerCreditsPill.classList.add('pill-off');
    routerCreditsPill.textContent = 'Credits: N/A';
    routerCreditsPill.title = billing.error || 'Billing unavailable';
  } else {
    routerCreditsPill.classList.add('pill-off');
    routerCreditsPill.textContent = 'Credits: —';
    routerCreditsPill.title = 'Click Check to fetch Hugging Face credits';
  }

  const spend = s.routerSpend;
  const convCost = spend?.conversationCostUsd ?? 0;
  const totalCost = spend?.totalTrackedCostUsd ?? 0;
  const pricing = spend?.activeModelPricing;
  const parts: string[] = [
    `Chat ~${formatUsd(convCost)}`,
    `All ~${formatUsd(totalCost)}`,
  ];
  if (pricing) {
    parts.push(`$${pricing.inputPer1M.toFixed(2)}/$${pricing.outputPer1M.toFixed(2)} per 1M`);
  } else if (s.hfTokenPresent) {
    parts.push('rates: Check');
  }
  routerCostText.textContent = parts.join(' · ');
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

  const ws = s.workspace;
  setAutoSyncWorkspace.checked = ws?.autoSyncWorkspace !== false;
  setAutoWorkspaceWritable.checked = ws?.autoWorkspaceWritable !== false;
  setRequireWriteApproval.checked = ws?.requireWriteApproval !== false;
  renderAllowedDirsList(ws?.allowedDirs || [], ws?.detectedWorkspaces || []);
}

function renderWorkspaceBar(s: AppState): void {
  const ws = s.workspace;
  const dirs = ws?.allowedDirs || [];
  const active = ws?.activeWorkingDir || '';
  const detectedSet = new Set(ws?.detectedWorkspaces || []);

  workspaceDirSelect.innerHTML = '';
  const noneOpt = document.createElement('option');
  noneOpt.value = '';
  noneOpt.textContent = dirs.length ? '(No active working dir)' : '(No workspace dirs — click Sync or + Dir)';
  workspaceDirSelect.appendChild(noneOpt);

  for (const d of dirs) {
    const opt = document.createElement('option');
    opt.value = d.path;
    const tag = d.writable ? 'RW' : 'RO';
    const openPrefix = detectedSet.has(d.path) ? 'OPEN · ' : '';
    opt.textContent = `[${openPrefix}${tag}] ${d.path}`;
    if (d.path === active) opt.selected = true;
    workspaceDirSelect.appendChild(opt);
  }

  workspaceToolsToggle.checked = ws?.toolsEnabled !== false;
  workspaceToolsToggle.disabled = dirs.length === 0;
  btnAttachFile.disabled = dirs.length === 0 || isSending;
}

function renderAllowedDirsList(dirs: AllowedDir[], detectedWorkspaces: string[] = []): void {
  allowedDirsList.innerHTML = '';
  if (dirs.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'allowed-dir-empty';
    empty.textContent = 'No allowed directories configured yet.';
    allowedDirsList.appendChild(empty);
    return;
  }

  const detectedSet = new Set(detectedWorkspaces);
  for (const d of dirs) {
    const row = document.createElement('div');
    row.className = 'allowed-dir-row';

    const pathSpan = document.createElement('span');
    pathSpan.className = 'allowed-dir-path';
    pathSpan.textContent = d.path;
    pathSpan.title = d.path;

    row.appendChild(pathSpan);

    if (detectedSet.has(d.path)) {
      const openBadge = document.createElement('span');
      openBadge.className = 'perm-auto';
      openBadge.textContent = 'OPEN';
      openBadge.title = 'Currently opened Antigravity workspace folder';
      row.appendChild(openBadge);
    }

    const permBtn = document.createElement('button');
    permBtn.type = 'button';
    permBtn.className = `perm-badge ${d.writable ? 'perm-rw' : 'perm-ro'}`;
    permBtn.textContent = d.writable ? 'RW' : 'RO';
    permBtn.title = d.writable ? 'Click to switch to read-only' : 'Click to allow writes/edits';
    permBtn.addEventListener('click', () => {
      callTool('app_manage_workspace', {
        action: 'toggle_writable',
        path: d.path,
        writable: !d.writable,
      });
    });

    const removeBtn = document.createElement('button');
    removeBtn.type = 'button';
    removeBtn.className = 'btn btn-sm';
    removeBtn.textContent = 'Remove';
    removeBtn.addEventListener('click', () => {
      callTool('app_manage_workspace', {
        action: 'remove_dir',
        path: d.path,
      });
    });

    row.appendChild(permBtn);
    row.appendChild(removeBtn);
    allowedDirsList.appendChild(row);
  }
}

function renderAttachedFiles(): void {
  attachedFilesRow.innerHTML = '';
  if (attachedFiles.length === 0) {
    attachedFilesRow.classList.add('hidden');
    return;
  }
  attachedFilesRow.classList.remove('hidden');
  for (const file of attachedFiles) {
    const chip = document.createElement('span');
    chip.className = 'attach-chip';
    chip.title = file.path;

    const label = document.createElement('span');
    label.textContent = file.name;

    const removeBtn = document.createElement('button');
    removeBtn.type = 'button';
    removeBtn.className = 'chip-remove';
    removeBtn.textContent = '×';
    removeBtn.setAttribute('aria-label', `Remove ${file.name}`);
    removeBtn.addEventListener('click', () => {
      attachedFiles = attachedFiles.filter((f) => f.path !== file.path);
      renderAttachedFiles();
      if (currentBrowse && !filePickerDrawer.classList.contains('hidden')) {
        renderBrowseEntries(currentBrowse);
      }
    });

    chip.appendChild(label);
    chip.appendChild(removeBtn);
    attachedFilesRow.appendChild(chip);
  }
}

function renderBrowseEntries(browse: BrowseState): void {
  currentBrowse = browse;
  pickerPathLabel.textContent = browse.isRoot ? 'Allowed directories' : browse.currentPath;
  btnPickerUp.disabled = browse.isRoot;
  pickerEntries.innerHTML = '';

  if (!browse.entries.length) {
    const empty = document.createElement('div');
    empty.className = 'picker-empty';
    empty.textContent = browse.isRoot
      ? 'No allowed directories configured. Click + Dir above to add one.'
      : 'Directory is empty.';
    pickerEntries.appendChild(empty);
    return;
  }

  for (const entry of browse.entries) {
    const btn = document.createElement('button');
    btn.type = 'button';
    const isSelected = !entry.isDir && attachedFiles.some((f) => f.path === entry.path);
    btn.className = `picker-item${isSelected ? ' selected' : ''}`;

    const nameSpan = document.createElement('span');
    nameSpan.textContent = entry.isDir ? `📁 ${entry.name}` : `📄 ${entry.name}`;

    const metaSpan = document.createElement('span');
    metaSpan.className = 'meta-text';
    if (entry.isDir) {
      metaSpan.textContent = entry.writable !== undefined ? (entry.writable ? 'RW' : 'RO') : 'Open';
    } else if (isSelected) {
      metaSpan.textContent = 'Attached';
    } else if (typeof entry.size === 'number') {
      metaSpan.textContent = entry.size < 1024 ? `${entry.size} B` : `${(entry.size / 1024).toFixed(1)} KB`;
    }

    btn.appendChild(nameSpan);
    btn.appendChild(metaSpan);
    btn.addEventListener('click', () => {
      if (entry.isDir) {
        browseDir(entry.path);
      } else {
        const exists = attachedFiles.some((f) => f.path === entry.path);
        if (exists) {
          attachedFiles = attachedFiles.filter((f) => f.path !== entry.path);
        } else {
          attachedFiles = [...attachedFiles, { path: entry.path, name: entry.name }];
        }
        renderAttachedFiles();
        renderBrowseEntries(browse);
      }
    });
    pickerEntries.appendChild(btn);
  }
}

async function browseDir(dirPath?: string): Promise<void> {
  try {
    const res = await app.callServerTool({
      name: 'app_browse_dir',
      arguments: dirPath ? { path: dirPath } : {},
    });
    if (res.isError) {
      const msg = (res.content?.[0] && 'text' in res.content[0] ? res.content[0].text : null) || 'Failed to browse directory.';
      showError(msg);
      return;
    }
    const payload = res.structuredContent as unknown as (AppState & { browse?: BrowseState }) | undefined;
    if (payload?.browse) {
      renderBrowseEntries(payload.browse);
    }
  } catch (err) {
    showError(String(err));
  }
}

function populatePendingBody(card: HTMLElement, statusText: string, steps: ToolStep[], elapsedSec: number): void {
  const existingBody = card.querySelector('.pending-body');
  if (existingBody) existingBody.remove();

  const wrap = document.createElement('div');
  wrap.className = 'pending-body';

  const row = document.createElement('div');
  row.className = 'thinking-status';

  const left = document.createElement('div');
  left.className = 'thinking-left';
  const elapsedPart = elapsedSec >= 1 ? ` (${elapsedSec.toFixed(0)}s)` : '';
  left.innerHTML = `<span class="thinking-dots" aria-hidden="true"><span></span><span></span><span></span></span><span>${escapeHtml(statusText + elapsedPart)}</span>`;
  row.appendChild(left);

  if (activeTurnId) {
    const stopBtn = document.createElement('button');
    stopBtn.type = 'button';
    stopBtn.className = 'btn btn-danger btn-sm';
    stopBtn.textContent = 'Stop';
    stopBtn.addEventListener('click', () => {
      cancelActiveTurn();
    });
    row.appendChild(stopBtn);
  }
  wrap.appendChild(row);

  if (steps.length > 0) {
    const stepsList = document.createElement('div');
    stepsList.className = 'live-steps-list';
    for (const step of steps) {
      const sRow = document.createElement('div');
      sRow.className = 'tool-step-row';
      const badge = document.createElement('span');
      badge.className = `tool-badge ${step.ok ? 'tool-badge-ok' : 'tool-badge-err'}`;
      badge.textContent = step.ok ? 'ok' : 'err';
      const txt = document.createElement('span');
      txt.textContent = `${step.tool}: ${step.summary}`;
      sRow.appendChild(badge);
      sRow.appendChild(txt);
      stepsList.appendChild(sRow);
    }
    wrap.appendChild(stepsList);
  }

  card.appendChild(wrap);
}

function buildPendingCard(modelLabel: string, backend: 'router' | 'job', statusText: string): HTMLElement {
  const card = document.createElement('article');
  card.id = 'pending-turn-card';
  card.className = 'msg msg-assistant msg-pending';

  const head = document.createElement('div');
  head.className = 'msg-head';
  const who = document.createElement('strong');
  who.textContent = modelLabel;
  head.appendChild(who);
  const tag = document.createElement('span');
  tag.textContent = backend === 'job' ? 'HF Job' : 'HF Router';
  head.appendChild(tag);
  card.appendChild(head);

  populatePendingBody(card, statusText, liveTurnSteps, liveTurnElapsed);
  return card;
}

function updatePendingCardInPlace(): void {
  const card = document.getElementById('pending-turn-card');
  if (!card) {
    if (state) renderMessages(state);
    return;
  }
  const nearBottom = chatMessages.scrollHeight - chatMessages.scrollTop - chatMessages.clientHeight < 90;
  const statusText = liveTurnStatus || pendingThinkingLabel || 'Thinking...';
  populatePendingBody(card, statusText, liveTurnSteps, liveTurnElapsed);
  if (nearBottom) {
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }
}

function buildApprovalCard(approval: PendingApproval): HTMLElement {
  const card = document.createElement('section');
  card.className = 'approval-card';

  const head = document.createElement('div');
  head.className = 'approval-head';
  const title = document.createElement('strong');
  title.textContent = `Approval Required: ${approval.toolName}`;
  const badge = document.createElement('span');
  badge.className = 'pill pill-warn';
  badge.textContent = approval.summary;
  head.appendChild(title);
  head.appendChild(badge);
  card.appendChild(head);

  const pathEl = document.createElement('div');
  pathEl.className = 'approval-path';
  pathEl.textContent = approval.targetPath;
  card.appendChild(pathEl);

  const diffEl = document.createElement('pre');
  diffEl.className = 'approval-diff';
  diffEl.textContent = approval.diff;
  card.appendChild(diffEl);

  const actions = document.createElement('div');
  actions.className = 'approval-actions';

  const rejectBtn = document.createElement('button');
  rejectBtn.type = 'button';
  rejectBtn.className = 'btn btn-danger btn-sm';
  rejectBtn.textContent = 'Reject';
  rejectBtn.disabled = isSending;
  rejectBtn.addEventListener('click', () => resolveApproval(approval.id, false));

  const approveBtn = document.createElement('button');
  approveBtn.type = 'button';
  approveBtn.className = 'btn btn-primary btn-sm';
  approveBtn.textContent = 'Approve & Continue';
  approveBtn.disabled = isSending;
  approveBtn.addEventListener('click', () => resolveApproval(approval.id, true));

  actions.appendChild(rejectBtn);
  actions.appendChild(approveBtn);
  card.appendChild(actions);
  return card;
}

function renderMessages(s: AppState): void {
  const conv = s.activeConversation;
  const baseMsgs = conv?.messages || [];
  const activePending = pendingTurn && pendingTurn.conversationId === s.activeConversationId ? pendingTurn : null;
  const msgs = [...baseMsgs];
  if (activePending && !msgs.some((m) => m.id === activePending.userMessage.id)) {
    msgs.push(activePending.userMessage);
  }
  const approval = s.pendingApproval && s.pendingApproval.conversationId === s.activeConversationId ? s.pendingApproval : null;

  chatMessages.innerHTML = '';

  if (msgs.length === 0 && !activePending && !approval) {
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    const modeLabel = s.mode === 'router'
      ? `HF Router (${s.routerModel})`
      : s.activeJob?.ready
        ? `HF Job ${s.activeJob.id.slice(0, 8)} (READY)`
        : 'HF Job mode (start or attach a job above)';
    empty.innerHTML = `<h3>NVIDIA Nemotron</h3><p>Active backend: <strong>${escapeHtml(modeLabel)}</strong></p><p>Ask a question below, attach files from your allowed workspace directories, or switch backends at the top.</p>`;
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

    if (m.attachments && m.attachments.length > 0) {
      const attRow = document.createElement('div');
      attRow.className = 'msg-attachments';
      for (const att of m.attachments) {
        const chip = document.createElement('span');
        chip.className = 'attach-chip';
        chip.title = att.path;
        chip.textContent = `📄 ${att.name}`;
        attRow.appendChild(chip);
      }
      card.appendChild(attRow);
    }

    if (m.toolSteps && m.toolSteps.length > 0) {
      const details = document.createElement('details');
      details.className = 'tool-steps';
      const summary = document.createElement('summary');
      summary.textContent = `Workspace Tools (${m.toolSteps.length})`;
      const list = document.createElement('div');
      list.className = 'tool-steps-list';
      for (const step of m.toolSteps) {
        const row = document.createElement('div');
        row.className = 'tool-step-row';
        const badge = document.createElement('span');
        badge.className = `tool-badge ${step.ok ? 'tool-badge-ok' : 'tool-badge-err'}`;
        badge.textContent = step.ok ? 'ok' : 'err';
        const txt = document.createElement('span');
        txt.textContent = `${step.tool}: ${step.summary}`;
        row.appendChild(badge);
        row.appendChild(txt);
        list.appendChild(row);
      }
      details.appendChild(summary);
      details.appendChild(list);
      card.appendChild(details);
    }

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

    if (m.toolWarning) {
      const warn = document.createElement('div');
      warn.className = 'tool-warning-note';
      warn.textContent = m.toolWarning;
      card.appendChild(warn);
    }

    if (m.role === 'assistant') {
      const foot = document.createElement('div');
      foot.className = 'msg-foot';
      const stats: string[] = [];
      if (typeof m.latencyMs === 'number') stats.push(`${(m.latencyMs / 1000).toFixed(1)}s`);
      if (m.tokens?.total) stats.push(`${m.tokens.total} tok`);
      if (typeof m.estimatedCostUsd === 'number') stats.push(`~${formatUsd(m.estimatedCostUsd)}`);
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

  if (activePending) {
    const toolsActive = Boolean(s.workspace?.toolsEnabled && s.workspace.allowedDirs.length > 0);
    const defaultLabel = toolsActive ? 'Thinking & working with workspace...' : 'Thinking...';
    const label = liveTurnStatus || defaultLabel;
    chatMessages.appendChild(buildPendingCard(activePending.modelLabel, activePending.backend, label));
  } else if (pendingThinkingLabel && isSending) {
    const modelLabel = s.mode === 'router' ? s.routerModel : (s.jobConfig?.modelRepo || 'Nemotron');
    const label = liveTurnStatus || pendingThinkingLabel;
    chatMessages.appendChild(buildPendingCard(modelLabel, s.mode, label));
  } else if (approval) {
    chatMessages.appendChild(buildApprovalCard(approval));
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

  if (
    next.activeTurn &&
    next.activeTurn.status === 'running' &&
    next.activeTurn.conversationId === next.activeConversationId &&
    !activeTurnId
  ) {
    isSending = true;
    pendingThinkingLabel = next.activeTurn.statusText || 'Working...';
    liveTurnStatus = next.activeTurn.statusText || '';
    liveTurnSteps = next.activeTurn.toolSteps || [];
    liveTurnElapsed = next.activeTurn.elapsedSec || 0;
    startTurnPolling(next.activeTurn.id, null);
  }

  renderRouterBar(next);
  renderJobBar(next);
  renderWorkspaceBar(next);
  renderSettings(next);
  renderMessages(next);
  updatePolling();

  convSelect.disabled = isSending;
  btnNewConv.disabled = isSending;
  btnClearConv.disabled = isSending;
  btnDeleteConv.disabled = isSending;

  if (isSending) {
    composerHint.textContent = 'Waiting for Nemotron...';
  } else if (next.pendingApproval && next.pendingApproval.conversationId === next.activeConversationId) {
    composerHint.textContent = 'Approve or reject the pending file change above to continue.';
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

function stopTurnPolling(): void {
  if (turnPollTimer !== null) {
    window.clearTimeout(turnPollTimer);
    turnPollTimer = null;
  }
}

function resetPendingTurnState(): void {
  stopTurnPolling();
  activeTurnId = null;
  pendingTurn = null;
  pendingThinkingLabel = null;
  liveTurnStatus = '';
  liveTurnSteps = [];
  liveTurnElapsed = 0;
  isSending = false;
}

async function cancelActiveTurn(): Promise<void> {
  const tid = activeTurnId;
  if (!tid) return;
  resetPendingTurnState();
  if (state) applyState(state);
  try {
    await callTool('app_cancel_turn', { turn_id: tid });
  } catch {
    // Ignore cancel errors
  }
}

function startTurnPolling(turnId: string, restoreCtx: RestorePromptContext | null): void {
  stopTurnPolling();
  activeTurnId = turnId;

  const pollOnce = async () => {
    if (activeTurnId !== turnId) return;
    try {
      const res = await app.callServerTool({ name: 'app_poll_turn', arguments: { turn_id: turnId } });
      if (activeTurnId !== turnId) return;

      const payload = res.structuredContent as unknown as (Partial<AppState> & { turn?: ActiveTurn }) | undefined;
      const turn = payload?.turn;

      if (turn && turn.status === 'running') {
        liveTurnStatus = turn.statusText || 'Working...';
        liveTurnSteps = turn.toolSteps || [];
        liveTurnElapsed = turn.elapsedSec || 0;
        updatePendingCardInPlace();
        turnPollTimer = window.setTimeout(pollOnce, 750);
        return;
      }

      resetPendingTurnState();
      if (res.isError) {
        const msg = (res.content?.[0] && 'text' in res.content[0] ? res.content[0].text : null) || turn?.error || 'Request failed.';
        showError(msg);
      } else {
        showError(null);
      }

      if (payload && 'activeConversation' in payload && payload.activeConversation) {
        applyState(payload as AppState);
      } else if (state) {
        applyState(state);
      }

      if (res.isError && restoreCtx) {
        const persisted = (state?.activeConversation?.messages?.length ?? 0) > restoreCtx.prevMsgCount;
        if (!persisted) {
          promptInput.value = restoreCtx.text;
          autoSizePrompt();
          attachedFiles = restoreCtx.attachments;
          renderAttachedFiles();
        }
      }
    } catch (err) {
      if (activeTurnId !== turnId) return;
      resetPendingTurnState();
      showError(String(err));
      if (state) applyState(state);
    }
  };

  turnPollTimer = window.setTimeout(pollOnce, 600);
}

function isMissingToolError(err: unknown, toolName: string): boolean {
  const s = String(err || '').toLowerCase();
  return s.includes(toolName.toLowerCase()) && (s.includes('not found') || s.includes('permission_denied'));
}

async function resolveApproval(approvalId: string, approved: boolean): Promise<void> {
  if (isSending || !state) return;
  isSending = true;
  liveTurnStatus = approved ? 'Applying change & continuing...' : 'Notifying Nemotron of rejection...';
  liveTurnSteps = [];
  liveTurnElapsed = 0;
  pendingThinkingLabel = liveTurnStatus;
  applyState(state);

  const fallbackSync = async () => {
    await callTool('app_resolve_tool_approval', { approval_id: approvalId, approved });
    resetPendingTurnState();
    if (state) applyState(state);
  };

  try {
    const res = await app.callServerTool({
      name: 'app_start_tool_approval',
      arguments: { approval_id: approvalId, approved },
    });
    if (res.isError) {
      const msg = (res.content?.[0] && 'text' in res.content[0] ? res.content[0].text : null) || 'Approval failed.';
      if (isMissingToolError(msg, 'app_start_tool_approval')) {
        await fallbackSync();
        return;
      }
      showError(msg);
      resetPendingTurnState();
      if (res.structuredContent) {
        applyState(res.structuredContent as unknown as AppState);
      } else if (state) {
        applyState(state);
      }
      return;
    }
    showError(null);
    const payload = res.structuredContent as unknown as (AppState & { turn?: ActiveTurn }) | undefined;
    if (payload?.turn?.id) {
      startTurnPolling(payload.turn.id, null);
      return;
    }
    resetPendingTurnState();
    if (payload) applyState(payload);
  } catch (err) {
    if (isMissingToolError(err, 'app_start_tool_approval')) {
      await fallbackSync();
      return;
    }
    resetPendingTurnState();
    showError(String(err));
    if (state) applyState(state);
  }
}

async function handleSend(): Promise<void> {
  const text = promptInput.value.trim();
  if (!text || isSending || !state) return;

  const savedAttachments = [...attachedFiles];
  const prevMsgCount = state.activeConversation?.messages?.length ?? 0;
  const restoreCtx: RestorePromptContext = { text, attachments: savedAttachments, prevMsgCount };
  const modelLabel = state.mode === 'router'
    ? state.routerModel
    : (state.jobConfig?.modelRepo || 'Nemotron');
  const sendArgs = {
    conversation_id: state.activeConversationId,
    message: text,
    mode: state.mode,
    model: state.mode === 'router' ? state.routerModel : undefined,
    attached_files: savedAttachments.length ? savedAttachments.map((f) => f.path) : undefined,
  };

  pendingTurn = {
    conversationId: state.activeConversationId,
    userMessage: {
      id: `pending-${Date.now()}`,
      role: 'user',
      content: text,
      attachments: savedAttachments.length ? savedAttachments : undefined,
      createdAt: new Date().toISOString(),
    },
    modelLabel,
    backend: state.mode,
  };

  isSending = true;
  liveTurnStatus = '';
  liveTurnSteps = [];
  liveTurnElapsed = 0;
  promptInput.value = '';
  autoSizePrompt();
  attachedFiles = [];
  renderAttachedFiles();
  filePickerDrawer.classList.add('hidden');
  applyState(state);

  const fallbackSync = async () => {
    const updated = await callTool('app_send_message', sendArgs);
    const persisted = (state?.activeConversation?.messages?.length ?? 0) > prevMsgCount;
    resetPendingTurnState();
    if (!updated && !persisted) {
      promptInput.value = text;
      autoSizePrompt();
      attachedFiles = savedAttachments;
      renderAttachedFiles();
    }
    if (state) applyState(state);
  };

  try {
    const res = await app.callServerTool({
      name: 'app_start_message',
      arguments: sendArgs,
    });
    if (res.isError) {
      const msg = (res.content?.[0] && 'text' in res.content[0] ? res.content[0].text : null) || 'Failed to send message.';
      if (isMissingToolError(msg, 'app_start_message')) {
        await fallbackSync();
        return;
      }
      showError(msg);
      resetPendingTurnState();
      promptInput.value = text;
      autoSizePrompt();
      attachedFiles = savedAttachments;
      renderAttachedFiles();
      if (res.structuredContent) {
        applyState(res.structuredContent as unknown as AppState);
      } else if (state) {
        applyState(state);
      }
      return;
    }
    showError(null);
    const payload = res.structuredContent as unknown as (AppState & { turn?: ActiveTurn }) | undefined;
    if (payload?.turn?.id) {
      startTurnPolling(payload.turn.id, restoreCtx);
      return;
    }
    resetPendingTurnState();
    if (payload) applyState(payload);
  } catch (err) {
    if (isMissingToolError(err, 'app_start_message')) {
      await fallbackSync();
      return;
    }
    resetPendingTurnState();
    showError(String(err));
    promptInput.value = text;
    autoSizePrompt();
    attachedFiles = savedAttachments;
    renderAttachedFiles();
    if (state) applyState(state);
  }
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
btnRefreshBilling.addEventListener('click', async () => {
  btnRefreshBilling.disabled = true;
  await callTool('app_refresh_billing', {});
  btnRefreshBilling.disabled = false;
});
btnOpenBilling.addEventListener('click', () => {
  app.openLink({ url: 'https://huggingface.co/settings/billing' });
});

jobFlavorSelect.addEventListener('change', () => {
  callTool('app_update_settings', {
    job_config: { flavor: jobFlavorSelect.value },
  });
});

btnStartJob.addEventListener('click', async () => {
  const selectedFlavor = jobFlavorSelect.value;
  isJobBusy = true;
  if (state) renderJobBar(state);
  await callTool('start_nemotron_job', {
    flavor: selectedFlavor,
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
    workspace: {
      autoSyncWorkspace: setAutoSyncWorkspace.checked,
      autoWorkspaceWritable: setAutoWorkspaceWritable.checked,
      requireWriteApproval: setRequireWriteApproval.checked,
    },
  });
  settingsDrawer.classList.add('hidden');
});

btnSyncWorkspace.addEventListener('click', async () => {
  btnSyncWorkspace.disabled = true;
  await callTool('app_sync_workspace', {});
  btnSyncWorkspace.disabled = false;
});

workspaceDirSelect.addEventListener('change', () => {
  callTool('app_manage_workspace', {
    action: 'set_active_dir',
    path: workspaceDirSelect.value,
  });
});

workspaceToolsToggle.addEventListener('change', () => {
  callTool('app_manage_workspace', {
    action: 'set_options',
    tools_enabled: workspaceToolsToggle.checked,
  });
});

btnOpenWsSettings.addEventListener('click', () => {
  settingsDrawer.classList.remove('hidden');
  workspaceSettingsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  setAddDirPath.focus();
});

btnAddDir.addEventListener('click', async () => {
  const dirPath = setAddDirPath.value.trim();
  if (!dirPath) return;
  const ok = await callTool('app_manage_workspace', {
    action: 'add_dir',
    path: dirPath,
    writable: setAddDirRw.checked,
  });
  if (ok) {
    setAddDirPath.value = '';
    setAddDirRw.checked = false;
  }
});

setAddDirPath.addEventListener('keydown', (e: KeyboardEvent) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    btnAddDir.click();
  }
});

btnAttachFile.addEventListener('click', () => {
  const willOpen = filePickerDrawer.classList.contains('hidden');
  filePickerDrawer.classList.toggle('hidden', !willOpen);
  if (willOpen) {
    const startPath = state?.workspace?.activeWorkingDir || undefined;
    browseDir(startPath);
  }
});

btnPickerClose.addEventListener('click', () => {
  filePickerDrawer.classList.add('hidden');
});

btnPickerUp.addEventListener('click', () => {
  if (!currentBrowse || currentBrowse.isRoot) return;
  browseDir(currentBrowse.parentPath || undefined);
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
  resetPendingTurnState();
  isJobBusy = false;
  if (state) applyState(state);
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

window.addEventListener('focus', () => {
  const now = Date.now();
  if (
    isSending ||
    !state ||
    !settingsDrawer.classList.contains('hidden') ||
    now - lastFocusSyncAt < 3000
  ) {
    return;
  }
  lastFocusSyncAt = now;
  app.callServerTool({ name: 'app_get_state', arguments: {} }).then((res) => {
    if (res.structuredContent && !isSending && settingsDrawer.classList.contains('hidden')) {
      const next = res.structuredContent as unknown as AppState;
      const wsChanged = JSON.stringify(next.workspace) !== JSON.stringify(state?.workspace);
      const convChanged = next.activeConversation?.updatedAt !== state?.activeConversation?.updatedAt;
      if (wsChanged || convChanged) {
        applyState(next);
      }
    }
  }).catch(() => {
    // Ignore transient focus sync errors
  });
});

init().catch((err) => {
  showError(`Failed to initialize MCP App: ${String(err)}`);
});
