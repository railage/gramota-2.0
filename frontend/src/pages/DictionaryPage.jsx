import React, { useMemo, useState } from 'react';
import { pluralWords } from '../services/format';

export default function DictionaryPage({ dictionary, onRemoveWord, onAddWord, isDbConnected }) {
  const [val, setVal] = useState('');
  const [filterQuery, setFilterQuery] = useState('');

  async function handleSubmit(e) {
    e.preventDefault();
    if (!val.trim()) return;
    await onAddWord(val.trim());
    setVal('');
  }

  const visibleWords = useMemo(() => {
    const q = filterQuery.trim().toLowerCase();
    if (!q) return dictionary;
    return dictionary.filter((w) => w.toLowerCase().includes(q));
  }, [dictionary, filterQuery]);

  return (
    <section className="panel">
      <div className="panel-header">
        <div className="panel-title">
          <span>Личный словарь</span>
          <span className="badge badge-green">
            {dictionary.length} {pluralWords(dictionary.length)}
          </span>
          <span className={isDbConnected ? 'badge' : 'badge badge-warn'}>
            {isDbConnected ? 'Сохранён' : 'Локально'}
          </span>
        </div>
        <span className="meta-text">
          Добавленные термины защищены во всех падежах
        </span>
      </div>

      <div className="panel-body">
        <form
          onSubmit={handleSubmit}
          style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}
        >
          <input
            type="text"
            className="input-field"
            style={{ flex: 1, minWidth: '240px' }}
            placeholder="Введите слово или несколько через запятую..."
            value={val}
            onChange={(e) => setVal(e.target.value)}
            aria-label="Новые слова и термины"
          />
          <button type="submit" className="btn btn-primary">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path d="M12 5V19M5 12H19" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
            </svg>
            Добавить
          </button>
        </form>

        {dictionary.length > 4 && (
          <div style={{ marginTop: '12px' }}>
            <input
              type="search"
              className="input-field"
              style={{ width: '280px', maxWidth: '100%', padding: '7px 11px', fontSize: '13px' }}
              placeholder="Поиск по словарю..."
              value={filterQuery}
              onChange={(e) => setFilterQuery(e.target.value)}
              aria-label="Поиск по личному словарю"
            />
          </div>
        )}

        <div className="chips-flow">
          {dictionary.length === 0 ? (
            <p className="meta-text" style={{ padding: '14px 0' }}>
              Список пуст. Добавьте слова или аббревиатуры, которые не нужно исправлять.
            </p>
          ) : visibleWords.length === 0 ? (
            <p className="meta-text" style={{ padding: '14px 0' }}>
              По запросу «{filterQuery}» ничего не найдено.
            </p>
          ) : (
            visibleWords.map((word) => (
              <span key={word} className="dict-chip">
                {word}
                <button
                  type="button"
                  className="dict-chip-del"
                  onClick={() => onRemoveWord(word)}
                  aria-label={`Удалить ${word}`}
                  title="Удалить из словаря"
                >
                  ×
                </button>
              </span>
            ))
          )}
        </div>
      </div>
    </section>
  );
}
