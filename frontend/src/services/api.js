const API_BASE_URL = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '');

export async function checkTextApi(text, mode = 'hybrid', whitelist = [], userId = 1, options = {}) {
  const response = await fetch(`${API_BASE_URL}/api/check`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text,
      mode,
      whitelist,
      user_id: userId,
      profile_slug: options.profileSlug || 'academic',
      document_id: options.documentId || null,
      tau_route: options.tauRoute ?? null,
      model: options.model || null,
    }),
  });

  if (!response.ok) {
    throw new Error(`Ошибка сервера: ${response.status}`);
  }
  return await response.json();
}

export async function checkTextStreamApi(
  { text, mode = 'hybrid', whitelist = [], userId = 1, profileSlug = 'academic', documentId = null, model = null },
  onEvent,
) {
  const response = await fetch(`${API_BASE_URL}/api/check/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text,
      mode,
      whitelist,
      user_id: userId,
      profile_slug: profileSlug,
      document_id: documentId,
      model,
    }),
  });

  if (!response.ok || !response.body) {
    throw new Error(`Ошибка потока: ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let finalEvent = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const parts = buffer.split('\n\n');
    buffer = parts.pop() || '';
    for (const part of parts) {
      for (const line of part.split('\n')) {
        if (line.startsWith('data: ')) {
          const parsed = JSON.parse(line.slice(6));
          if (onEvent) onEvent(parsed);
          if (parsed.event === 'done') finalEvent = parsed;
        }
      }
    }
  }

  if (buffer.trim().startsWith('data: ')) {
    const parsed = JSON.parse(buffer.trim().slice(6));
    if (onEvent) onEvent(parsed);
    if (parsed.event === 'done') finalEvent = parsed;
  }

  return finalEvent;
}

export async function getProfilesApi() {
  const response = await fetch(`${API_BASE_URL}/api/profiles`);
  if (!response.ok) throw new Error('Не удалось загрузить профили');
  const data = await response.json();
  return data.profiles || [];
}

export async function getModelsApi() {
  const response = await fetch(`${API_BASE_URL}/api/models`);
  if (!response.ok) throw new Error('Не удалось получить список моделей');
  return await response.json();
}

export async function uploadDocumentApi(file, userId = 1, profileSlug = 'academic') {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('user_id', String(userId));
  formData.append('profile_slug', profileSlug);

  const response = await fetch(`${API_BASE_URL}/api/documents/upload`, {
    method: 'POST',
    body: formData,
  });
  if (!response.ok) {
    const errData = await response.json().catch(() => ({}));
    throw new Error(errData.detail || `Ошибка загрузки: ${response.status}`);
  }
  return await response.json();
}

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export async function exportCorrectedDocxApi({
  documentId = null,
  correctedText,
  filename = 'gramota_corrected.docx',
  sessionId = null,
  acceptedCount = 0,
  rejectedCount = 0,
}) {
  const endpoint = documentId
    ? `${API_BASE_URL}/api/documents/${documentId}/export`
    : `${API_BASE_URL}/api/export/docx`;

  const response = await fetch(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      corrected_text: correctedText,
      filename,
      format: 'docx',
      session_id: sessionId,
      accepted_count: acceptedCount,
      rejected_count: rejectedCount,
    }),
  });
  if (!response.ok) throw new Error('Не удалось экспортировать .docx');
  const blob = await response.blob();
  const base = filename.replace(/\.[^.]+$/, '');
  triggerBlobDownload(blob, `${base}_corrected.docx`);
}

export async function exportReportDocxApi({
  documentId = null,
  filename = 'gramota_report.docx',
  originalText,
  correctedText,
  errors,
  algorithm = '',
}) {
  const endpoint = documentId
    ? `${API_BASE_URL}/api/documents/${documentId}/report`
    : `${API_BASE_URL}/api/export/report`;

  const response = await fetch(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      filename,
      original_text: originalText,
      corrected_text: correctedText,
      errors,
      algorithm,
    }),
  });
  if (!response.ok) throw new Error('Не удалось сформировать отчёт');
  const blob = await response.blob();
  const base = filename.replace(/\.[^.]+$/, '');
  triggerBlobDownload(blob, `${base}_report.docx`);
}

export async function saveDecisionsApi(sessionId, decisions) {
  if (!sessionId || !decisions.length) return null;
  const response = await fetch(`${API_BASE_URL}/api/sessions/${sessionId}/decisions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ decisions }),
  });
  if (!response.ok) return null;
  return await response.json();
}

export async function getAnalyticsApi(userId = 1) {
  const response = await fetch(`${API_BASE_URL}/api/analytics?user_id=${userId}`);
  if (!response.ok) throw new Error('Не удалось получить аналитику');
  return await response.json();
}

export async function getHistoryApi(userId = 1) {
  const response = await fetch(`${API_BASE_URL}/api/history?user_id=${userId}`);
  if (!response.ok) throw new Error('Не удалось получить историю');
  const data = await response.json();
  return data.history || [];
}

export async function clearHistoryApi(userId = 1) {
  const response = await fetch(`${API_BASE_URL}/api/history?user_id=${userId}`, {
    method: 'DELETE',
  });
  if (!response.ok) throw new Error('Не удалось очистить историю');
  return await response.json();
}

export async function getDictionaryApi(userId = 1) {
  const response = await fetch(`${API_BASE_URL}/api/dictionary?user_id=${userId}`);
  if (!response.ok) throw new Error('Не удалось получить словарь');
  const data = await response.json();
  return data.words || [];
}

export async function addWordApi(word, category = 'термин', userId = 1) {
  const response = await fetch(`${API_BASE_URL}/api/dictionary/add`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ word, category, user_id: userId }),
  });
  if (!response.ok) throw new Error('Не удалось добавить слово');
  return await response.json();
}

export async function removeWordApi(word, userId = 1) {
  const response = await fetch(`${API_BASE_URL}/api/dictionary/remove`, {
    method: 'DELETE',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ word, user_id: userId }),
  });
  if (!response.ok) throw new Error('Не удалось удалить слово');
  return await response.json();
}

export async function checkHealthApi() {
  const response = await fetch(`${API_BASE_URL}/api/health`);
  if (!response.ok) throw new Error('Бэкенд недоступен');
  return await response.json();
}

export function getCurrentUser() {
  try {
    const data = localStorage.getItem('gramota_user');
    if (data) {
      const parsed = JSON.parse(data);
      if (parsed && parsed.email) {
        return parsed;
      }
    }
  } catch {
    // игнорируем повреждённый JSON в localStorage
  }
  return null;
}

export function getEffectiveUserId() {
  const user = getCurrentUser();
  return user?.id || 1;
}

export function getUserDisplayName(user) {
  if (!user) return '';
  const name = (user.full_name || '').trim();
  if (name && !name.includes('Студент ПМИ')) {
    return name;
  }
  if (user.email) {
    return user.email.split('@')[0];
  }
  return 'Аккаунт';
}

export function setCurrentUser(user) {
  localStorage.setItem('gramota_user', JSON.stringify(user));
  window.dispatchEvent(new Event('gramota_auth_change'));
}

export function logoutUser() {
  localStorage.removeItem('gramota_user');
  window.dispatchEvent(new Event('gramota_auth_change'));
}

export async function authApi(email, password = '', name = '') {
  const response = await fetch(`${API_BASE_URL}/api/auth`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password, name, role: 'user' }),
  });

  if (response.status === 401) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Неверный пароль');
  }
  if (response.ok) {
    const data = await response.json();
    if (data.user) {
      setCurrentUser(data.user);
      return data.user;
    }
  }
  throw new Error('Сервер авторизации недоступен');
}
