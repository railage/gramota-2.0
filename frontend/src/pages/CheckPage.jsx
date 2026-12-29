import React, { useState, useMemo, useEffect, useRef } from 'react';
import ErrorCard from '../components/ErrorCard';
import CustomSelect from '../components/CustomSelect';
import { formatDuration, pluralWords } from '../services/format';
import {
  checkHealthApi,
  checkTextApi,
  checkTextStreamApi,
  exportCorrectedDocxApi,
  exportReportDocxApi,
  getEffectiveUserId,
  getModelsApi,
  saveDecisionsApi,
  uploadDocumentApi,
} from '../services/api';
import { INITIAL_RULES } from '../constants/rules';

const TEXT_PRESETS = [
  {
    id: 'classic',
    label: 'Опечатки и -тся/-ться',
    text: 'Студент пришол на лекцыю и хочет научится программировать. Преподаватель проверил проэкт и поставил отличную оцэнку.',
  },
  {
    id: 'prepositions',
    label: 'Предлоги и контекст',
    text: 'Мы ждали отчёта втечении двух часов, но все споры оказались безтолку. Согласно приказа декана комиссия проверила роботу студента.',
  },
  {
    id: 'thesis',
    label: 'Научный текст',
    text: 'В рамках научной статьи подробно исследованна гибридная система анализа текстов. Эксперемент показал стабильный рост точности при снижении задержки на 12 процентов.',
  },
  {
    id: 'business',
    label: 'Деловое письмо',
    text: 'Уважаемые колеги, на сегодняшний день договар готов и в течении дня будет отправлен. Просим в обязательном порядке подтвердить получение.',
  },
];

const MODES = [
  { value: 'hybrid', label: 'Умный (правила + ИИ)' },
  { value: 'stats', label: 'Словарный (без ИИ)' },
  { value: 'fast', label: 'Быстрый (опечатки)' },
  { value: 'llm', label: 'Только нейросеть' },
];

const DEFAULT_MODEL_OPTIONS = [
  { value: 'qwen2.5:3b', label: 'Qwen 2.5 3B (рекомендуемая)', sub: 'Сильная локальная модель (Ollama)' },
  { value: 'sage-fredt5-95m', label: 'SAGE FredT5-95M', sub: 'Быстрая русская модель (CPU)' },
  { value: 'gemma2:2b', label: 'Gemma 2 2B', sub: 'Компактная LLM Google (Ollama)' },
  { value: 'qwen2.5:1.5b', label: 'Qwen 2.5 1.5B', sub: 'Лёгкая модель (Ollama)' },
];

const MODEL_META = {
  'qwen2.5:3b': { label: 'Qwen 2.5 3B (рекомендуемая)', sub: 'Сильная локальная модель (Ollama)' },
  'sage-fredt5-95m': { label: 'SAGE FredT5-95M', sub: 'Быстрая русская модель (CPU)' },
  'gemma2:2b': { label: 'Gemma 2 2B', sub: 'Компактная LLM Google (Ollama)' },
  'qwen2.5:1.5b': { label: 'Qwen 2.5 1.5B', sub: 'Лёгкая модель (Ollama)' },
};

const TYPE_NAMES = {
  spelling: 'Орфография',
  grammar: 'Грамматика',
  punctuation: 'Пунктуация',
  context: 'Контекст',
};

const STYLE_PROFILES = [
  { value: 'academic', label: 'Научный текст' },
  { value: 'business', label: 'Деловой стиль' },
  { value: 'free', label: 'Обычный текст' },
];

const FILTER_OPTIONS = [
  { id: 'all', label: 'Все' },
  { id: 'spelling', label: 'Орфография' },
  { id: 'grammar', label: 'Грамматика' },
  { id: 'punctuation', label: 'Пунктуация' },
  { id: 'context', label: 'Контекст' },
];

function mapBackendErrors(rawErrors = []) {
  return rawErrors.map((err) => ({
    id: err.id || `err_${err.start}_${err.end}`,
    wrong: err.word,
    fix: err.replacement,
    suggestions: err.suggestions || [err.replacement],
    rawType: err.type || 'spelling',
    type: err.type || 'spelling',
    start: err.start,
    end: err.end,
    origStart: err.start,
    origEnd: err.end,
    message: err.message,
    rule: err.rule,
    source: err.source || 'statistical',
    confidence: err.confidence,
  }));
}

function computeWordDiff(origText, currText) {
  const a = origText.split(/(\s+)/);
  const b = currText.split(/(\s+)/);
  const m = a.length;
  const n = b.length;

  if (m * n > 250000) {
    return [
      { kind: 'del', text: origText },
      { kind: 'ins', text: currText },
    ];
  }

  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
      else dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
    }
  }

  const parts = [];
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      parts.push({ kind: 'eq', text: a[i] });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      parts.push({ kind: 'del', text: a[i++] });
    } else {
      parts.push({ kind: 'ins', text: b[j++] });
    }
  }
  while (i < m) parts.push({ kind: 'del', text: a[i++] });
  while (j < n) parts.push({ kind: 'ins', text: b[j++] });
  return parts;
}

const STYLE_TYPE_LABELS = {
  repeat: 'Повтор',
  long_sentence: 'Длинная фраза',
  cliche: 'Штамп',
};

function shiftSpanList(items = [], cutEnd, delta) {
  if (!delta || !Array.isArray(items)) return items || [];
  return items.map((item) =>
    item.start >= cutEnd ? { ...item, start: item.start + delta, end: item.end + delta } : item
  );
}

function pushTextSegmentsWithStyle(segments, chunkText, chunkStart, styleTip) {
  if (!styleTip || styleTip.end <= chunkStart || styleTip.start >= chunkStart + chunkText.length) {
    segments.push({
      kind: 'text',
      key: `t_${chunkStart}_${chunkStart + chunkText.length}`,
      content: chunkText,
    });
    return;
  }

  const localStart = Math.max(0, styleTip.start - chunkStart);
  const localEnd = Math.min(chunkText.length, styleTip.end - chunkStart);

  if (localStart > 0) {
    segments.push({
      kind: 'text',
      key: `t_${chunkStart}_${chunkStart + localStart}`,
      content: chunkText.slice(0, localStart),
    });
  }
  if (localEnd > localStart) {
    segments.push({
      kind: 'style',
      key: `s_${chunkStart + localStart}_${chunkStart + localEnd}`,
      styleId: styleTip.id,
      content: chunkText.slice(localStart, localEnd),
    });
  }
  if (localEnd < chunkText.length) {
    segments.push({
      kind: 'text',
      key: `t_${chunkStart + localEnd}_${chunkStart + chunkText.length}`,
      content: chunkText.slice(localEnd),
    });
  }
}

function buildHighlightedSegments(text, errors, focusedStyleTip = null) {
  if (!text) return [{ kind: 'text', key: 'plain', content: '' }];

  const sorted = [...errors].sort((a, b) => a.start - b.start);
  const segments = [];
  let cursor = 0;

  for (const err of sorted) {
    if (err.start < cursor || err.end > text.length || err.start >= err.end) {
      continue;
    }
    if (err.start > cursor) {
      pushTextSegmentsWithStyle(
        segments,
        text.slice(cursor, err.start),
        cursor,
        focusedStyleTip
      );
    }
    segments.push({
      kind: 'error',
      key: `e_${err.id}`,
      content: text.slice(err.start, err.end),
      error: err,
    });
    cursor = err.end;
  }

  if (cursor < text.length) {
    pushTextSegmentsWithStyle(
      segments,
      text.slice(cursor),
      cursor,
      focusedStyleTip
    );
  }
  return segments;
}

export default function CheckPage({ dictionary, addToDictionary, activeText, setActiveText }) {
  const [text, setText] = useState(
    () =>
      activeText ||
      'Студент пришол на лекцыю и хочет научится программировать. Согласно приказа ректора красивая девушка читает сложный задачу. Если пойдет дождь мы останемся дома.'
  );
  const [baselineText, setBaselineText] = useState(text);
  const [viewTab, setViewTab] = useState('editor'); // 'editor' | 'highlight' | 'diff'

  const [mode, setMode] = useState('hybrid');
  const [profileSlug, setProfileSlug] = useState('academic');
  const [modelOptions, setModelOptions] = useState(DEFAULT_MODEL_OPTIONS);
  const [selectedModel, setSelectedModel] = useState('qwen2.5:3b');
  const [documentInfo, setDocumentInfo] = useState(null);

  const [errors, setErrors] = useState([]);
  const [selectedErrorId, setSelectedErrorId] = useState(null);
  const [popoverState, setPopoverState] = useState(null); // { id, alignRight, flipTop }
  const [typeFilter, setTypeFilter] = useState('all');
  const viewerRef = useRef(null);

  const [sessionId, setSessionId] = useState(null);
  const [lastCheckErrors, setLastCheckErrors] = useState([]);
  const [routingSummary, setRoutingSummary] = useState(null);
  const [readability, setReadability] = useState(null);
  const [styleReport, setStyleReport] = useState(null);
  const [rightTab, setRightTab] = useState('errors'); // 'errors' | 'style'
  const [focusedStyleTip, setFocusedStyleTip] = useState(null);
  const [algoName, setAlgoName] = useState('');
  const [execTimeMs, setExecTimeMs] = useState(null);

  const [loading, setLoading] = useState(false);
  const [streamProgress, setStreamProgress] = useState(null);
  const [statusError, setStatusError] = useState('');
  const [copied, setCopied] = useState(false);
  const [acceptedCount, setAcceptedCount] = useState(0);
  const [rejectedCount, setRejectedCount] = useState(0);
  const [undoStack, setUndoStack] = useState([]);
  const [engineOnline, setEngineOnline] = useState(null); // null | true | false
  const [isDraggingFile, setIsDraggingFile] = useState(false);

  useEffect(() => {
    try {
      localStorage.setItem('gramota_draft_text', text);
    } catch {
      // игнорируем переполнение localStorage
    }
  }, [text]);

  useEffect(() => {
    let active = true;
    checkHealthApi()
      .then((h) => {
        if (active && h?.status === 'healthy') setEngineOnline(true);
      })
      .catch(() => {
        if (active) setEngineOnline(false);
      });

    getModelsApi()
      .then((res) => {
        if (!active || !res) return;
        if (Array.isArray(res.items) && res.items.length > 0) {
          const opts = res.items.map((item) => {
            const meta = MODEL_META[item.id];
            return {
              value: item.id,
              label: meta ? meta.label : item.id,
              sub: meta ? meta.sub : item.name,
            };
          });
          setModelOptions(opts);
          if (res.default_model) setSelectedModel(res.default_model);
        }
      })
      .catch(() => {});

    function onDocClick(e) {
      if (!e.target.closest('.inline-err-anchor, .legend-step-btn, .error-diff-btn')) {
        setPopoverState(null);
      }
    }
    function onKeyDown(e) {
      if (e.key === 'Escape') setPopoverState(null);
    }
    document.addEventListener('click', onDocClick);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      active = false;
      document.removeEventListener('click', onDocClick);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  async function runCheck(currentText = text) {
    if (!currentText.trim()) {
      setErrors([]);
      return;
    }

    setLoading(true);
    setStatusError('');
    setBaselineText(currentText);
    setAcceptedCount(0);
    setRejectedCount(0);
    setSelectedErrorId(null);
    setPopoverState(null);
    setUndoStack([]);
    setFocusedStyleTip(null);
    setTypeFilter('all');
    setStreamProgress(null);

    const userId = getEffectiveUserId();
    const useStream = mode === 'hybrid' || mode === 'llm';

    try {
      let foundCount = 0;
      if (useStream) {
        const doneEvent = await checkTextStreamApi(
          {
            text: currentText,
            mode,
            whitelist: dictionary,
            userId,
            profileSlug,
            documentId: documentInfo?.document_id || null,
            model: selectedModel,
          },
          (ev) => {
            if (ev.event === 'stage1_stats') {
              const mapped = mapBackendErrors(ev.errors);
              foundCount = mapped.length;
              setErrors(mapped);
              setStreamProgress({
                step: 0,
                total: ev.routed_count || 0,
                totalSentences: ev.total_sentences || 0,
              });
            } else if (ev.event === 'llm_progress') {
              setStreamProgress((prev) => ({
                step: ev.step,
                total: ev.total_routed,
                totalSentences: prev?.totalSentences || 0,
              }));
            } else if (ev.event === 'done') {
              const mapped = mapBackendErrors(ev.errors);
              foundCount = mapped.length;
              setErrors(mapped);
              setLastCheckErrors(ev.errors || []);
              setSessionId(ev.session_id || null);
              setRoutingSummary(ev.routing_summary || null);
              setReadability(ev.readability || null);
              setStyleReport(ev.style_report || null);
              setAlgoName(ev.algorithm || '');
              setExecTimeMs(ev.execution_time_ms ?? null);
              setStreamProgress(null);
            }
          }
        );
        if (!doneEvent) throw new Error('Пустой ответ сервера');
      } else {
        const data = await checkTextApi(currentText, mode, dictionary, userId, {
          profileSlug,
          documentId: documentInfo?.document_id || null,
          model: selectedModel,
        });
        const mapped = mapBackendErrors(data.errors);
        foundCount = mapped.length;
        setErrors(mapped);
        setLastCheckErrors(data.errors || []);
        setSessionId(data.session_id || null);
        setRoutingSummary(data.routing_summary || null);
        setReadability(data.readability || null);
        setStyleReport(data.style_report || null);
        setAlgoName(data.algorithm || '');
        setExecTimeMs(data.execution_time_ms ?? null);
      }

      if (foundCount > 0) {
        setRightTab('errors');
        if (viewTab === 'editor') setViewTab('highlight');
      }
    } catch {
      setStreamProgress(null);
      const list = [];
      INITIAL_RULES.forEach((rule) => {
        if (dictionary.some((w) => w.toLowerCase() === rule.wrong.toLowerCase())) return;
        const idx = currentText.toLowerCase().indexOf(rule.wrong.toLowerCase());
        if (idx !== -1) {
          list.push({
            id: `local_${idx}`,
            wrong: currentText.slice(idx, idx + rule.wrong.length),
            fix: rule.fix,
            suggestions: [rule.fix],
            rawType: 'spelling',
            type: rule.type,
            start: idx,
            end: idx + rule.wrong.length,
            origStart: idx,
            origEnd: idx + rule.wrong.length,
            message: 'Базовая офлайн-подсказка',
            source: 'statistical',
          });
        }
      });
      setErrors(list);
      if (list.length > 0 && viewTab === 'editor') {
        setViewTab('highlight');
      }
      setStatusError('Сервер проверки недоступен — показаны базовые офлайн-подсказки.');
    } finally {
      setLoading(false);
    }
  }

  async function processUploadedFile(file) {
    if (!file) return;
    setStatusError('');
    setLoading(true);
    try {
      const uploaded = await uploadDocumentApi(file, getEffectiveUserId(), profileSlug);
      setDocumentInfo(uploaded);
      setText(uploaded.raw_text);
      setBaselineText(uploaded.raw_text);
      setReadability(uploaded.readability || null);
      if (setActiveText) setActiveText(uploaded.raw_text);
      setErrors([]);
      setStyleReport(null);
      setFocusedStyleTip(null);
      setUndoStack([]);
      setViewTab('editor');
    } catch (err) {
      setStatusError(err.message || 'Ошибка загрузки документа');
    } finally {
      setLoading(false);
    }
  }

  async function handleFileUpload(e) {
    const file = e.target.files?.[0];
    await processUploadedFile(file);
    e.target.value = '';
  }

  function handleDragOver(e) {
    e.preventDefault();
    if (!isDraggingFile) setIsDraggingFile(true);
  }

  function handleDragLeave(e) {
    if (!e.currentTarget.contains(e.relatedTarget)) {
      setIsDraggingFile(false);
    }
  }

  async function handleDrop(e) {
    e.preventDefault();
    setIsDraggingFile(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) await processUploadedFile(file);
  }

  function applyPreset(presetText) {
    setText(presetText);
    setBaselineText(presetText);
    if (setActiveText) setActiveText(presetText);
    setErrors([]);
    setStyleReport(null);
    setFocusedStyleTip(null);
    setSelectedErrorId(null);
    setPopoverState(null);
    setUndoStack([]);
    setDocumentInfo(null);
    setViewTab('editor');
  }

  function pushUndoSnapshot() {
    setUndoStack((prev) => [
      ...prev.slice(-24),
      {
        text,
        errors,
        styleReport,
        selectedErrorId,
        acceptedCount,
        rejectedCount,
      },
    ]);
  }

  function computePopoverPosition(btnEl) {
    let alignRight = false;
    let flipTop = false;
    if (viewerRef.current && btnEl) {
      const btnRect = btnEl.getBoundingClientRect();
      const boxRect = viewerRef.current.getBoundingClientRect();
      if (btnRect.left + 305 > boxRect.right) alignRight = true;
      if (btnRect.bottom + 210 > boxRect.bottom && btnRect.top - 210 > boxRect.top) flipTop = true;
    }
    return { alignRight, flipTop };
  }

  function locateErrorInViewer(err, { openPopover = true, scrollCard = true, resetFilter = false } = {}) {
    if (!err) return;
    setSelectedErrorId(err.id);
    if (resetFilter) setTypeFilter('all');
    if (viewTab !== 'highlight') setViewTab('highlight');

    if (scrollCard) {
      const cardEl = document.getElementById(`err-card-${err.id}`);
      if (cardEl) {
        cardEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        const container = viewerRef.current;
        if (!container) return;
        const btnEl = container.querySelector(`[data-err-id="${CSS.escape(String(err.id))}"]`);
        if (btnEl) {
          btnEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
          if (openPopover) {
            const pos = computePopoverPosition(btnEl);
            setPopoverState({ id: err.id, ...pos });
          }
        }
      });
    });
  }

  function locateStyleTipInViewer(tip) {
    if (!tip) return;
    setFocusedStyleTip(tip);
    setPopoverState(null);
    setSelectedErrorId(null);
    if (viewTab !== 'highlight') setViewTab('highlight');

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        const container = viewerRef.current;
        if (!container) return;
        const markEl = container.querySelector(`[data-style-id="${CSS.escape(String(tip.id))}"]`);
        if (markEl) {
          markEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
      });
    });
  }

  function handleAcceptStyleTip(tip) {
    if (!tip || !tip.replacement) return;
    let start = tip.start;
    let end = tip.end;
    if (text.slice(start, end) !== tip.snippet) {
      const idx = text.indexOf(tip.snippet);
      if (idx === -1) return;
      start = idx;
      end = idx + tip.snippet.length;
    }

    pushUndoSnapshot();
    const rep = tip.replacement;
    const delta = rep.length - (end - start);
    const nextText = text.slice(0, start) + rep + text.slice(end);
    setText(nextText);
    if (setActiveText) setActiveText(nextText);
    setFocusedStyleTip(null);
    setAcceptedCount((c) => c + 1);
    setErrors((prev) =>
      shiftSpanList(prev.filter((e) => e.end <= start || e.start >= end), end, delta)
    );
    setStyleReport((prev) => {
      if (!prev) return prev;
      const nextTips = shiftSpanList(
        prev.tips.filter((t) => t.id !== tip.id),
        end,
        delta
      );
      return {
        ...prev,
        tips: nextTips,
        metrics: {
          ...prev.metrics,
          cliche_count: Math.max(0, (prev.metrics?.cliche_count || 1) - 1),
        },
      };
    });
  }

  function handleUndo() {
    if (undoStack.length === 0) return;
    const snap = undoStack[undoStack.length - 1];
    setUndoStack((prev) => prev.slice(0, -1));
    setText(snap.text);
    if (setActiveText) setActiveText(snap.text);
    setErrors(snap.errors);
    if (snap.styleReport !== undefined) setStyleReport(snap.styleReport);
    setFocusedStyleTip(null);
    setSelectedErrorId(snap.selectedErrorId);
    setAcceptedCount(snap.acceptedCount);
    setRejectedCount(snap.rejectedCount);
    setPopoverState(null);
  }

  function handleSelectSuggestion(errItem, newFix) {
    setErrors((prev) =>
      prev.map((e) => (e.id === errItem.id ? { ...e, fix: newFix } : e))
    );
  }

  function handleAccept(errItem, { advanceFocus = false } = {}) {
    let start = errItem.start;
    let end = errItem.end;

    if (text.slice(start, end) !== errItem.wrong) {
      const fallbackIdx = text.indexOf(errItem.wrong);
      if (fallbackIdx === -1) return;
      start = fallbackIdx;
      end = fallbackIdx + errItem.wrong.length;
    }

    pushUndoSnapshot();

    const rep = errItem.fix ?? '';
    const delta = rep.length - (end - start);
    const nextText = text.slice(0, start) + rep + text.slice(end);
    const curFiltered = typeFilter === 'all' ? errors : errors.filter((e) => (e.rawType || 'spelling') === typeFilter);
    const curPos = curFiltered.findIndex((e) => e.id === errItem.id);

    const nextErrors = shiftSpanList(
      errors.filter((e) => e.id !== errItem.id),
      end,
      delta
    );

    setText(nextText);
    if (setActiveText) setActiveText(nextText);
    setErrors(nextErrors);
    setStyleReport((prev) =>
      prev ? { ...prev, tips: shiftSpanList(prev.tips, end, delta) } : prev
    );
    setFocusedStyleTip(null);
    setAcceptedCount((c) => c + 1);
    setPopoverState(null);
    if (selectedErrorId === errItem.id) setSelectedErrorId(null);
    saveDecisionsApi(sessionId, [
      { start: errItem.origStart, end: errItem.origEnd, accepted: true },
    ]);

    if (advanceFocus) {
      const nextFiltered = typeFilter === 'all' ? nextErrors : nextErrors.filter((e) => (e.rawType || 'spelling') === typeFilter);
      if (nextFiltered.length > 0) {
        const nextIdx = curPos >= 0 ? Math.min(curPos, nextFiltered.length - 1) : 0;
        locateErrorInViewer(nextFiltered[nextIdx], { openPopover: true, scrollCard: true });
      }
    }
  }

  function handleDismiss(errItem, { advanceFocus = false } = {}) {
    pushUndoSnapshot();
    const curFiltered = typeFilter === 'all' ? errors : errors.filter((e) => (e.rawType || 'spelling') === typeFilter);
    const curPos = curFiltered.findIndex((e) => e.id === errItem.id);
    const nextErrors = errors.filter((e) => e.id !== errItem.id);

    setErrors(nextErrors);
    setRejectedCount((c) => c + 1);
    setPopoverState(null);
    if (selectedErrorId === errItem.id) setSelectedErrorId(null);
    saveDecisionsApi(sessionId, [
      { start: errItem.origStart, end: errItem.origEnd, accepted: false },
    ]);

    if (advanceFocus) {
      const nextFiltered = typeFilter === 'all' ? nextErrors : nextErrors.filter((e) => (e.rawType || 'spelling') === typeFilter);
      if (nextFiltered.length > 0) {
        const nextIdx = curPos >= 0 ? Math.min(curPos, nextFiltered.length - 1) : 0;
        locateErrorInViewer(nextFiltered[nextIdx], { openPopover: true, scrollCard: true });
      }
    }
  }

  function handleAddDict(errItem) {
    pushUndoSnapshot();
    addToDictionary(errItem.wrong);
    if (popoverState?.id === errItem.id) setPopoverState(null);
    if (selectedErrorId === errItem.id) setSelectedErrorId(null);
    setErrors((prev) => prev.filter((e) => e.wrong.toLowerCase() !== errItem.wrong.toLowerCase()));
  }

  function handleFixAll() {
    if (errors.length === 0) return;
    pushUndoSnapshot();
    const ordered = [...errors].sort((a, b) => b.start - a.start);
    let next = text;
    let lastStart = text.length + 1;
    const appliedDecisions = [];

    for (const errItem of ordered) {
      if (errItem.end > lastStart || errItem.start < 0 || errItem.end > next.length) continue;
      if (next.slice(errItem.start, errItem.end) !== errItem.wrong) continue;
      const rep = errItem.fix ?? '';
      next = next.slice(0, errItem.start) + rep + next.slice(errItem.end);
      lastStart = errItem.start;
      appliedDecisions.push({
        start: errItem.origStart,
        end: errItem.origEnd,
        accepted: true,
      });
    }

    setText(next);
    if (setActiveText) setActiveText(next);
    setErrors([]);
    setFocusedStyleTip(null);
    setSelectedErrorId(null);
    setPopoverState(null);
    setAcceptedCount((c) => c + appliedDecisions.length);
    saveDecisionsApi(sessionId, appliedDecisions);
  }

  async function handleExportDocx() {
    try {
      await exportCorrectedDocxApi({
        documentId: documentInfo?.document_id || null,
        correctedText: text,
        filename: documentInfo?.filename || 'gramota_text.docx',
        sessionId,
        acceptedCount,
        rejectedCount,
      });
    } catch (err) {
      setStatusError(err.message);
    }
  }

  async function handleExportReport() {
    try {
      await exportReportDocxApi({
        documentId: documentInfo?.document_id || null,
        filename: documentInfo?.filename || 'gramota_text.docx',
        originalText: baselineText,
        correctedText: text,
        errors: lastCheckErrors,
        algorithm: algoName,
      });
    } catch (err) {
      setStatusError(err.message);
    }
  }

  function copyText() {
    if (navigator.clipboard) {
      navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  }

  function openInlinePopover(err, e) {
    e.stopPropagation();
    setSelectedErrorId(err.id);
    const cardEl = document.getElementById(`err-card-${err.id}`);
    if (cardEl) {
      cardEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
    if (popoverState?.id === err.id) {
      setPopoverState(null);
      return;
    }
    const pos = computePopoverPosition(e.currentTarget);
    setPopoverState({ id: err.id, ...pos });
  }

  const diffTokens = useMemo(() => computeWordDiff(baselineText, text), [baselineText, text]);
  const highlightedSegments = useMemo(
    () => buildHighlightedSegments(text, errors, focusedStyleTip),
    [text, errors, focusedStyleTip]
  );
  const styleTips = useMemo(() => styleReport?.tips || [], [styleReport]);
  const styleMetrics = styleReport?.metrics || null;
  const filteredErrors = useMemo(() => {
    if (typeFilter === 'all') return errors;
    return errors.filter((e) => (e.rawType || 'spelling') === typeFilter);
  }, [errors, typeFilter]);

  function stepError(delta) {
    if (filteredErrors.length === 0) return;
    const curIdx = filteredErrors.findIndex((e) => e.id === (popoverState?.id || selectedErrorId));
    let nextIdx;
    if (curIdx === -1) {
      nextIdx = delta > 0 ? 0 : filteredErrors.length - 1;
    } else {
      nextIdx = (curIdx + delta + filteredErrors.length) % filteredErrors.length;
    }
    locateErrorInViewer(filteredErrors[nextIdx], { openPopover: true, scrollCard: true });
  }

  const activeErrorIdx = filteredErrors.findIndex((e) => e.id === (popoverState?.id || selectedErrorId));
  const keyNavRef = useRef({});
  useEffect(() => {
    keyNavRef.current = {
      viewTab,
      filteredErrors,
      activeErr: activeErrorIdx >= 0 ? filteredErrors[activeErrorIdx] : null,
      popoverOpenId: popoverState?.id || null,
      undoLen: undoStack.length,
      stepError,
      handleAccept,
      handleDismiss,
      handleUndo,
    };
  });

  useEffect(() => {
    function onHighlightKeys(e) {
      const target = e.target;
      const inEditable =
        target &&
        (target.tagName === 'TEXTAREA' ||
          target.tagName === 'INPUT' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable);

      const st = keyNavRef.current;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !e.shiftKey) {
        if (!inEditable && st.viewTab !== 'editor' && st.undoLen > 0) {
          e.preventDefault();
          st.handleUndo();
        }
        return;
      }

      if (inEditable || st.viewTab !== 'highlight' || st.filteredErrors.length === 0) return;

      if (e.key === 'ArrowRight') {
        e.preventDefault();
        st.stepError(1);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        st.stepError(-1);
      } else if (e.key === 'Enter' && st.activeErr) {
        const isSafeFocus =
          !target ||
          target === document.body ||
          target.classList.contains('inline-err-btn') ||
          target.classList.contains('legend-step-btn');
        if (isSafeFocus) {
          e.preventDefault();
          st.handleAccept(st.activeErr, { advanceFocus: true });
        }
      } else if (e.key === 'Delete' && st.activeErr) {
        e.preventDefault();
        st.handleDismiss(st.activeErr, { advanceFocus: true });
      }
    }

    document.addEventListener('keydown', onHighlightKeys);
    return () => document.removeEventListener('keydown', onHighlightKeys);
  }, []);

  const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0;
  const progressPct = useMemo(() => {
    if (!streamProgress) return 0;
    if (streamProgress.total === 0) return 100;
    return Math.max(12, Math.round((streamProgress.step / streamProgress.total) * 100));
  }, [streamProgress]);

  return (
    <div>
      {/* Понятная панель настроек и документов в одну строку */}
      <div className="editor-toolbar">
        <div className="toolbar-group">
          <CustomSelect
            label="Режим:"
            value={mode}
            options={MODES}
            onChange={setMode}
          />
          {(mode === 'hybrid' || mode === 'llm') && (
            <CustomSelect
              label="Модель:"
              value={selectedModel}
              options={modelOptions}
              onChange={setSelectedModel}
            />
          )}
          <CustomSelect
            label="Стиль:"
            value={profileSlug}
            options={STYLE_PROFILES}
            onChange={setProfileSlug}
          />
        </div>

        <div className="toolbar-group">
          {engineOnline !== null && (
            <span
              className={engineOnline ? 'badge badge-green' : 'badge badge-warn'}
              title={engineOnline ? 'Сервер проверки готов (1.54M слов)' : 'Нет связи с сервером на 127.0.0.1:8000'}
            >
              <span
                className="status-dot"
                style={{ background: engineOnline ? 'var(--accent)' : 'var(--err-grammar)' }}
                aria-hidden="true"
              />
              {engineOnline ? 'Ядро готово' : 'Офлайн'}
            </span>
          )}
          <label className="btn btn-secondary btn-sm" style={{ cursor: 'pointer' }}>
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path
                d="M12 16V4M12 4L7 9M12 4L17 9M4 17V19C4 20.1046 4.89543 21 6 21H18C19.1046 21 20 20.1046 20 19V17"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            Загрузить файл
            <input
              type="file"
              accept=".docx,.pdf,.txt,.md"
              onChange={handleFileUpload}
              style={{ display: 'none' }}
            />
          </label>
          <button type="button" className="btn btn-ghost btn-sm" onClick={handleExportDocx} disabled={!text.trim()}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path
                d="M12 4V16M12 16L7 11M12 16L17 11M4 19H20"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            Скачать .docx
          </button>
          <button type="button" className="btn btn-ghost btn-sm" onClick={handleExportReport} disabled={!text.trim()}>
            Отчёт .docx
          </button>
        </div>
      </div>

      {statusError && (
        <div
          style={{
            marginBottom: '14px',
            padding: '10px 14px',
            background: 'var(--err-grammar-bg)',
            border: '1px solid rgba(251, 191, 36, 0.35)',
            borderRadius: 'var(--radius-md)',
            color: 'var(--err-grammar)',
            fontSize: '13.5px',
          }}
        >
          {statusError}
        </div>
      )}

      <div className="editor-split">
        <section className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <span>{documentInfo ? documentInfo.filename : 'Текст для проверки'}</span>
              {readability && readability.readability_label && (
                <span className="badge badge-green">
                  {readability.readability_label}
                </span>
              )}
            </div>

            <div className="toolbar-group">
              <div className="segmented-control" role="tablist" aria-label="Вид текста">
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewTab === 'editor'}
                  className={viewTab === 'editor' ? 'seg-btn active' : 'seg-btn'}
                  onClick={() => setViewTab('editor')}
                >
                  Редактор
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewTab === 'highlight'}
                  className={viewTab === 'highlight' ? 'seg-btn active' : 'seg-btn'}
                  onClick={() => setViewTab('highlight')}
                >
                  Подсветка{errors.length > 0 ? ` (${errors.length})` : ''}
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={viewTab === 'diff'}
                  className={viewTab === 'diff' ? 'seg-btn active' : 'seg-btn'}
                  onClick={() => setViewTab('diff')}
                >
                  Было / Стало
                </button>
              </div>

              {undoStack.length > 0 && viewTab !== 'editor' && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={handleUndo}
                  title="Отменить последнюю правку (Ctrl + Z)"
                >
                  ↩ Отменить
                </button>
              )}
              <button type="button" className="btn btn-ghost btn-sm" onClick={copyText}>
                {copied ? 'Скопировано' : 'Копировать'}
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => {
                  setText('');
                  setBaselineText('');
                  if (setActiveText) setActiveText('');
                  try {
                    localStorage.removeItem('gramota_draft_text');
                  } catch {
                    // игнорируем ошибки localStorage
                  }
                  setErrors([]);
                  setStyleReport(null);
                  setFocusedStyleTip(null);
                  setUndoStack([]);
                  setSelectedErrorId(null);
                  setDocumentInfo(null);
                  setViewTab('editor');
                }}
              >
                Очистить
              </button>
            </div>
          </div>

          <div
            className={`panel-body editor-drop-zone${isDraggingFile ? ' dragging' : ''}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
          >
            {isDraggingFile && (
              <div className="drop-overlay" aria-hidden="true">
                Отпустите файл (.docx, .pdf, .txt), чтобы загрузить в редактор
              </div>
            )}

            {viewTab === 'editor' ? (
              <textarea
                className="textarea-editor"
                value={text}
                onKeyDown={(e) => {
                  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !loading && text.trim()) {
                    e.preventDefault();
                    runCheck(text);
                  }
                }}
                onChange={(e) => {
                  const val = e.target.value;
                  setText(val);
                  if (setActiveText) setActiveText(val);
                  if (errors.length > 0 || styleReport) {
                    setErrors([]);
                    setStyleReport(null);
                    setFocusedStyleTip(null);
                    setSelectedErrorId(null);
                  }
                }}
                placeholder="Вставьте текст или перетащите сюда .docx, .pdf или .txt файл (Ctrl + Enter для проверки)..."
                aria-label="Текст для проверки"
              />
            ) : viewTab === 'highlight' ? (
              <div>
                <div className="highlight-legend" aria-label="Обозначения типов ошибок">
                  <span className="legend-item">
                    <span className="legend-dot dot-spelling" aria-hidden="true" />
                    Орфография
                  </span>
                  <span className="legend-item">
                    <span className="legend-dot dot-grammar" aria-hidden="true" />
                    Грамматика
                  </span>
                  <span className="legend-item">
                    <span className="legend-dot dot-punctuation" aria-hidden="true" />
                    Пунктуация
                  </span>
                  <span className="legend-item">
                    <span className="legend-dot dot-context" aria-hidden="true" />
                    Контекст / ИИ
                  </span>
                  {filteredErrors.length > 0 ? (
                    <div className="legend-stepper">
                      <button
                        type="button"
                        className="legend-step-btn"
                        onClick={() => stepError(-1)}
                        title="Предыдущая ошибка (стрелка ←)"
                        aria-label="Предыдущая ошибка"
                      >
                        ←
                      </button>
                      <span className="meta-text">
                        {activeErrorIdx >= 0
                          ? `${activeErrorIdx + 1} / ${filteredErrors.length}`
                          : `Ошибок: ${filteredErrors.length}`}
                      </span>
                      <button
                        type="button"
                        className="legend-step-btn"
                        onClick={() => stepError(1)}
                        title="Следующая ошибка (стрелка →)"
                        aria-label="Следующая ошибка"
                      >
                        →
                      </button>
                      <span className="meta-text legend-keys-hint">Enter испр.</span>
                    </div>
                  ) : (
                    <span className="meta-text" style={{ marginLeft: 'auto' }}>
                      Ошибок не осталось
                    </span>
                  )}
                </div>
                <div className="highlight-viewer" ref={viewerRef} aria-label="Текст с отмеченными ошибками">
                {highlightedSegments.map((seg) => {
                  if (seg.kind === 'text') {
                    return <React.Fragment key={seg.key}>{seg.content}</React.Fragment>;
                  }
                  if (seg.kind === 'style') {
                    return (
                      <mark key={seg.key} data-style-id={seg.styleId} className="style-focus-mark">
                        {seg.content}
                      </mark>
                    );
                  }
                  const err = seg.error;
                  const typeClass = `type-${err.rawType || 'spelling'}`;
                  const isSel = selectedErrorId === err.id;
                  const isPopOpen = popoverState?.id === err.id;
                  const popCls = `inline-popover${popoverState?.alignRight ? ' align-right' : ''}${popoverState?.flipTop ? ' flip-top' : ''}`;
                  const sugList = err.suggestions && err.suggestions.length > 0 ? err.suggestions.slice(0, 4) : [err.fix];
                  return (
                    <span key={seg.key} className="inline-err-anchor">
                      <button
                        type="button"
                        data-err-id={err.id}
                        className={`inline-err-btn ${typeClass}${isSel ? ' selected' : ''}`}
                        onClick={(e) => openInlinePopover(err, e)}
                        title={`${err.wrong} → ${err.fix}`}
                      >
                        {seg.content}
                      </button>

                      {isPopOpen && (
                        <div className={popCls} role="dialog" aria-label="Исправление ошибки">
                          <div className="inline-popover-head">
                            <span className="badge">{TYPE_NAMES[err.rawType] || 'Ошибка'}</span>
                            <button
                              type="button"
                              className="inline-popover-close"
                              onClick={() => setPopoverState(null)}
                              aria-label="Закрыть подсказку"
                            >
                              ×
                            </button>
                          </div>

                          <div className="error-diff-line" style={{ marginBottom: 0 }}>
                            <span className="token-wrong">{err.wrong}</span>
                            <span style={{ color: 'var(--text-muted)' }}>→</span>
                            <span className="token-fix">{err.fix || 'удалить'}</span>
                          </div>

                          {err.message && (
                            <p style={{ color: 'var(--text-secondary)', fontSize: '12.5px' }}>{err.message}</p>
                          )}

                          {sugList.length > 1 && (
                            <div className="suggestions-row" style={{ marginBottom: 0 }}>
                              {sugList.map((s) => (
                                <button
                                  key={s}
                                  type="button"
                                  className={s === err.fix ? 'sugg-btn active' : 'sugg-btn'}
                                  onClick={() => handleSelectSuggestion(err, s)}
                                >
                                  {s || 'удалить'}
                                </button>
                              ))}
                            </div>
                          )}

                          <div className="error-actions" style={{ paddingTop: '4px' }}>
                            <button type="button" className="btn btn-primary btn-sm" onClick={() => handleAccept(err)}>
                              Исправить
                            </button>
                            <button type="button" className="btn btn-ghost btn-sm" onClick={() => handleDismiss(err)}>
                              Пропустить
                            </button>
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              style={{ marginLeft: 'auto' }}
                              onClick={() => handleAddDict(err)}
                            >
                              + Словарь
                            </button>
                          </div>
                        </div>
                      )}
                    </span>
                  );
                })}
                </div>
              </div>
            ) : (
              <div>
                <div className="highlight-legend">
                  <span className="meta-text">
                    Сравнение с исходным текстом • Принято правок: <strong>{acceptedCount}</strong> • Пропущено: <strong>{rejectedCount}</strong>
                  </span>
                </div>
                <div className="diff-viewer" aria-label="Сравнение изменений">
                  {diffTokens.map((part, idx) => {
                    if (part.kind === 'del') {
                      return (
                        <span key={idx} className="diff-del">
                          {part.text}
                        </span>
                      );
                    }
                    if (part.kind === 'ins') {
                      return (
                        <span key={idx} className="diff-ins">
                          {part.text}
                        </span>
                      );
                    }
                    return <React.Fragment key={idx}>{part.text}</React.Fragment>;
                  })}
                </div>
              </div>
            )}

            <div className="quick-presets-row" aria-label="Готовые примеры для проверки">
              <span className="meta-text">Примеры:</span>
              {TEXT_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  className="preset-chip-btn"
                  onClick={() => applyPreset(preset.text)}
                >
                  {preset.label}
                </button>
              ))}
            </div>

            {streamProgress && (
              <div className="progress-box">
                <span className="meta-text">
                  {streamProgress.total === 0
                    ? 'Быстрая проверка завершена'
                    : `Локальная нейросеть проверяет сложные предложения (${streamProgress.step} из ${streamProgress.total})...`}
                </span>
                <div className="progress-track" aria-hidden="true">
                  <div className="progress-fill" style={{ width: `${progressPct}%` }} />
                </div>
              </div>
            )}

            <div className="editor-footer">
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
                <span className="meta-text">
                  {text.length} симв. • {wordCount} {pluralWords(wordCount)}
                </span>
                {execTimeMs !== null && (
                  <span className="meta-text">• Проверено за {formatDuration(execTimeMs)}</span>
                )}
              </div>

              <div className="toolbar-group">
                {errors.length > 0 && (
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={handleFixAll}
                    disabled={loading}
                  >
                    Исправить все ({errors.length})
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => runCheck(text)}
                  disabled={loading || !text.trim()}
                  title="Запустить проверку (Ctrl + Enter)"
                >
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <path
                      d="M5 13L9 17L19 7"
                      stroke="currentColor"
                      strokeWidth="2.4"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                  {loading ? 'Проверка...' : 'Проверить текст'}
                  <span className="kbd-hint">Ctrl+↵</span>
                </button>
              </div>
            </div>

            {routingSummary && (
              <div
                style={{
                  marginTop: '10px',
                  paddingTop: '10px',
                  borderTop: '1px solid var(--border-subtle)',
                  display: 'flex',
                  gap: '10px',
                  flexWrap: 'wrap',
                  alignItems: 'center',
                }}
              >
                {routingSummary.ollama_available === false ? (
                  <span className="badge badge-warn">
                    Локальная нейросеть не запущена — сработала проверка по словарю и правилам
                  </span>
                ) : routingSummary.routed_to_llm > 0 ? (
                  <span className="meta-text">
                    Нейросеть дополнительно проверила сложные предложения ({routingSummary.routed_to_llm} из {routingSummary.total_sentences}).
                  </span>
                ) : (
                  <span className="meta-text">
                    Все предложения проверены по словарю и правилам без задержки нейросети
                  </span>
                )}
              </div>
            )}
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div className="segmented-control" role="tablist" aria-label="Раздел анализа">
              <button
                type="button"
                role="tab"
                aria-selected={rightTab === 'errors'}
                className={rightTab === 'errors' ? 'seg-btn active' : 'seg-btn'}
                onClick={() => setRightTab('errors')}
              >
                Замечания ({errors.length})
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={rightTab === 'style'}
                className={rightTab === 'style' ? 'seg-btn active' : 'seg-btn'}
                onClick={() => setRightTab('style')}
              >
                Стиль{styleReport ? ` (${styleTips.length})` : ''}
              </button>
            </div>
            {(acceptedCount > 0 || rejectedCount > 0) && (
              <span className="meta-text">
                Принято: {acceptedCount} • Пропущено: {rejectedCount}
              </span>
            )}
          </div>

          <div className="panel-body">
            {rightTab === 'errors' ? (
              <>
                {errors.length > 0 && (
                  <div className="filter-pills" role="group" aria-label="Фильтр ошибок">
                    {FILTER_OPTIONS.map((opt) => {
                      const count =
                        opt.id === 'all'
                          ? errors.length
                          : errors.filter((e) => (e.rawType || 'spelling') === opt.id).length;
                      if (opt.id !== 'all' && count === 0) return null;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          className={typeFilter === opt.id ? 'filter-pill active' : 'filter-pill'}
                          onClick={() => setTypeFilter(opt.id)}
                        >
                          {opt.label} ({count})
                        </button>
                      );
                    })}
                  </div>
                )}

                <div className="errors-stack">
                  {loading && errors.length === 0 ? (
                    <div className="empty-state-box">
                      <span className="meta-text">Проверяем текст...</span>
                    </div>
                  ) : filteredErrors.length === 0 ? (
                    <div className="empty-state-box">
                      <svg width="30" height="30" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                        <circle cx="12" cy="12" r="9" stroke="#22C55E" strokeOpacity="0.45" strokeWidth="1.8" />
                        <path d="M8.5 12.5L11 15L16 9.5" stroke="#22C55E" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                      <p style={{ fontSize: '13.5px', maxWidth: '30ch' }}>
                        {errors.length === 0
                          ? styleReport
                            ? 'Ошибок орфографии и грамматики не найдено.'
                            : 'Нажмите «Проверить текст» для анализа или загрузите документ сверху.'
                          : 'По выбранному фильтру замечаний нет.'}
                      </p>
                      {styleReport && (
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => setRightTab('style')}
                        >
                          {styleTips.length > 0
                            ? `Советы по стилю (${styleTips.length}) →`
                            : 'Посмотреть разбор стиля →'}
                        </button>
                      )}
                    </div>
                  ) : (
                    filteredErrors.map((errItem) => (
                      <ErrorCard
                        key={errItem.id}
                        error={errItem}
                        isSelected={selectedErrorId === errItem.id}
                        onSelect={setSelectedErrorId}
                        onLocate={(item) => locateErrorInViewer(item, { openPopover: true, scrollCard: false })}
                        onAccept={handleAccept}
                        onDismiss={handleDismiss}
                        onAddToDict={handleAddDict}
                        onSelectSuggestion={handleSelectSuggestion}
                      />
                    ))
                  )}
                </div>
              </>
            ) : (
              <div className="errors-stack">
                {!styleMetrics ? (
                  <div className="empty-state-box">
                    <p style={{ fontSize: '13.5px', maxWidth: '30ch' }}>
                      Нажмите «Проверить текст» — покажем повторы слов рядом, слишком длинные фразы и штампы.
                    </p>
                  </div>
                ) : (
                  <>
                    <div className="style-metrics-grid">
                      <div className="style-metric-cell">
                        <span className="meta-text">Чтение</span>
                        <strong>
                          {styleMetrics.reading_time_sec >= 60
                            ? `~${Math.round(styleMetrics.reading_time_sec / 60)} мин`
                            : `~${styleMetrics.reading_time_sec} сек`}
                        </strong>
                      </div>
                      <div className="style-metric-cell">
                        <span className="meta-text">Предложений</span>
                        <strong>{styleMetrics.sentence_count}</strong>
                      </div>
                      <div className="style-metric-cell">
                        <span className="meta-text">Слов в фразе</span>
                        <strong>{styleMetrics.avg_sentence_len}</strong>
                      </div>
                      <div className="style-metric-cell">
                        <span className="meta-text">Советов</span>
                        <strong>{styleTips.length}</strong>
                      </div>
                    </div>

                    {styleTips.length === 0 ? (
                      <div className="style-clean-box">
                        <strong>Текст читается легко</strong>
                        <p>
                          Близких повторов слов, канцеляризмов и перегруженных предложений не обнаружено.
                        </p>
                      </div>
                    ) : (
                      styleTips.map((tip) => (
                        <div
                          key={tip.id}
                          className={`style-card${focusedStyleTip?.id === tip.id ? ' selected' : ''}`}
                        >
                          <div className="error-card-top">
                            <span className={`style-badge kind-${tip.kind}`}>
                              {STYLE_TYPE_LABELS[tip.kind] || 'Совет'}
                            </span>
                            <span className="meta-text">{tip.title}</span>
                          </div>

                          <div className="error-diff-line" style={{ fontSize: '13.5px' }}>
                            <span style={{ color: 'var(--text-primary)' }}>«{tip.snippet}»</span>
                            {tip.replacement && (
                              <>
                                <span style={{ color: 'var(--text-muted)' }}>→</span>
                                <span className="token-fix">{tip.replacement}</span>
                              </>
                            )}
                          </div>

                          <p className="error-msg">{tip.message}</p>

                          <div className="error-actions">
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              onClick={() => locateStyleTipInViewer(tip)}
                            >
                              Показать в тексте
                            </button>
                            {tip.replacement && (
                              <button
                                type="button"
                                className="btn btn-primary btn-sm"
                                onClick={() => handleAcceptStyleTip(tip)}
                              >
                                Заменить
                              </button>
                            )}
                          </div>
                        </div>
                      ))
                    )}
                  </>
                )}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
