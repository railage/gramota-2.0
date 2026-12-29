import React from 'react';

const TYPE_LABELS = {
  spelling: 'Орфография',
  grammar: 'Грамматика',
  punctuation: 'Пунктуация',
  context: 'Контекст',
};

const SOURCE_LABELS = {
  statistical: 'Словарь',
  ngram: 'Контекст',
  morphology: 'Правило',
  llm: 'Нейросеть',
};

export default function ErrorCard({
  error,
  isSelected = false,
  onSelect,
  onLocate,
  onAccept,
  onDismiss,
  onAddToDict,
  onSelectSuggestion,
}) {
  const suggestions =
    error.suggestions && error.suggestions.length > 0 ? error.suggestions : [error.fix];
  const rawType = error.rawType || 'spelling';
  const typeClass = `type-${TYPE_LABELS[rawType] ? rawType : 'spelling'}`;
  const typeTitle = TYPE_LABELS[rawType] || error.type || 'Ошибка';
  const sourceTitle = SOURCE_LABELS[error.source] || 'Проверка';
  const confPct = typeof error.confidence === 'number' ? Math.round(error.confidence * 100) : null;

  return (
    <div
      id={`err-card-${error.id}`}
      className={`error-card ${typeClass}${isSelected ? ' selected' : ''}`}
      onMouseEnter={() => onSelect && onSelect(error.id)}
    >
      <div className="error-card-top">
        <span className="error-type-label">{typeTitle}</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <span className="meta-text">{sourceTitle}</span>
          {confPct !== null && (
            <span className="conf-meter" title="Уверенность проверки">
              <span className="conf-bar-track" aria-hidden="true">
                <span className="conf-bar-fill" style={{ width: `${confPct}%` }} />
              </span>
              {confPct}%
            </span>
          )}
        </div>
      </div>

      <button
        type="button"
        className="error-diff-btn"
        onClick={() => onLocate && onLocate(error)}
        title="Показать и выделить слово в тексте"
      >
        <span className="token-wrong">{error.wrong}</span>
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <path
            d="M5 12H19M19 12L13 6M19 12L13 18"
            stroke="#848F89"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
        <span className="token-fix">{error.fix || 'удалить'}</span>
      </button>

      {error.message && <p className="error-msg">{error.message}</p>}

      {suggestions.length > 1 && (
        <div className="suggestions-row">
          <span className="meta-text">Варианты:</span>
          {suggestions.map((s) => (
            <button
              key={s}
              type="button"
              className={s === error.fix ? 'sugg-btn active' : 'sugg-btn'}
              onClick={() => onSelectSuggestion && onSelectSuggestion(error, s)}
            >
              {s || 'удалить'}
            </button>
          ))}
        </div>
      )}

      <div className="error-actions">
        <button type="button" className="btn btn-primary btn-sm" onClick={() => onAccept(error)}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <path d="M5 13L9 17L19 7" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          Исправить
        </button>
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => onDismiss(error)}>
          Пропустить
        </button>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          style={{ marginLeft: 'auto' }}
          onClick={() => onAddToDict(error)}
        >
          + В словарь
        </button>
      </div>
    </div>
  );
}
