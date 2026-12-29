export function pluralWords(n) {
  const abs = Math.abs(Number(n) || 0);
  const m100 = abs % 100;
  const m10 = abs % 10;
  if (m100 >= 11 && m100 <= 14) return 'слов';
  if (m10 === 1) return 'слово';
  if (m10 >= 2 && m10 <= 4) return 'слова';
  return 'слов';
}

export function formatDuration(ms) {
  if (ms === null || ms === undefined) return '—';
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} с` : `${Math.round(ms)} мс`;
}
