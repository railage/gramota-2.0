import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';

const DEMO_SCENARIOS = [
  {
    id: 'typo',
    label: 'Опечатки',
    parts: [
      { kind: 'text', value: 'Студент ' },
      { kind: 'err', id: 'w1', wrong: 'пришол', fix: 'пришёл', errType: 'spelling' },
      { kind: 'text', value: ' на ' },
      { kind: 'err', id: 'w2', wrong: 'лекцыю', fix: 'лекцию', errType: 'spelling' },
      { kind: 'text', value: ' и забыл конспект.' },
    ],
  },
  {
    id: 'grammar',
    label: 'Грамматика',
    parts: [
      { kind: 'text', value: 'Согласно ' },
      { kind: 'err', id: 'g1', wrong: 'приказа', fix: 'приказу', errType: 'grammar' },
      { kind: 'text', value: ' важно ' },
      { kind: 'err', id: 'g2', wrong: 'научится', fix: 'научиться', errType: 'grammar' },
      { kind: 'text', value: ' писать чисто.' },
    ],
  },
  {
    id: 'context',
    label: 'Контекст',
    parts: [
      { kind: 'text', value: 'Мы ждали ' },
      { kind: 'err', id: 'c1', wrong: 'втечении', fix: 'в течение', errType: 'grammar' },
      { kind: 'text', value: ' часа, но спорили ' },
      { kind: 'err', id: 'c2', wrong: 'безтолку', fix: 'без толку', errType: 'context' },
      { kind: 'text', value: '.' },
    ],
  },
];

export default function HomePage({ onTryText }) {
  const navigate = useNavigate();
  const [scenarioIdx, setScenarioIdx] = useState(0);
  const [fixedMap, setFixedMap] = useState({});

  const scenario = DEMO_SCENARIOS[scenarioIdx];
  const errParts = scenario.parts.filter((p) => p.kind === 'err');
  const fixedCount = errParts.filter((p) => fixedMap[p.id]).length;
  const allFixed = fixedCount === errParts.length;

  function toggleOne(id) {
    setFixedMap((prev) => ({ ...prev, [id]: !prev[id] }));
  }

  function toggleAll() {
    const next = {};
    if (!allFixed) {
      for (const p of errParts) next[p.id] = true;
    }
    setFixedMap((prev) => ({ ...prev, ...next }));
    if (allFixed) {
      setFixedMap({});
    }
  }

  function openScenarioInEditor() {
    const rawSentence = scenario.parts
      .map((p) => (p.kind === 'err' ? p.wrong : p.value))
      .join('');
    if (onTryText) onTryText(rawSentence);
    navigate('/check');
  }

  return (
    <div>
      <section className="hero-card">
        <div className="hero-split">
          <div>
            <div className="hero-kicker">
              <span className="status-dot" aria-hidden="true" />
              <span>Локальная проверка русского текста</span>
            </div>

            <h1 className="hero-title">
              Автоматическая коррекция русскоязычных текстов
            </h1>

            <p className="hero-desc">
              Находит опечатки, ошибки в падежах, слитные предлоги и неточности по смыслу — прямо на
              вашем компьютере, без отправки документов в облако.
            </p>

            <div className="hero-actions">
              <button type="button" className="btn btn-primary" onClick={() => navigate('/check')}>
                Открыть редактор
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path
                    d="M5 12H19M19 12L13 6M19 12L13 18"
                    stroke="currentColor"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </button>
              <button type="button" className="btn btn-secondary" onClick={() => navigate('/about')}>
                О системе
              </button>
            </div>
          </div>

          <div className="demo-widget">
            <div className="demo-widget-top">
              <div className="demo-tabs" role="tablist" aria-label="Примеры проверки">
                {DEMO_SCENARIOS.map((sc, idx) => (
                  <button
                    key={sc.id}
                    type="button"
                    role="tab"
                    aria-selected={scenarioIdx === idx}
                    className={scenarioIdx === idx ? 'demo-tab-btn active' : 'demo-tab-btn'}
                    onClick={() => {
                      setScenarioIdx(idx);
                      setFixedMap({});
                    }}
                  >
                    {sc.label}
                  </button>
                ))}
              </div>
              <span className={allFixed ? 'badge badge-green' : 'badge badge-warn'}>
                {allFixed
                  ? `Исправлено ${errParts.length} / ${errParts.length}`
                  : `Ошибок: ${errParts.length - fixedCount}`}
              </span>
            </div>

            <div className="demo-widget-text">
              {scenario.parts.map((part, i) => {
                if (part.kind === 'text') {
                  return <React.Fragment key={i}>{part.value}</React.Fragment>;
                }
                const isFixed = Boolean(fixedMap[part.id]);
                return isFixed ? (
                  <button
                    key={part.id}
                    type="button"
                    className="demo-inline-btn demo-word-ok"
                    onClick={() => toggleOne(part.id)}
                    title="Нажмите, чтобы вернуть исходное слово"
                  >
                    {part.fix}
                  </button>
                ) : (
                  <button
                    key={part.id}
                    type="button"
                    className={`demo-inline-btn inline-err-btn type-${part.errType}`}
                    onClick={() => toggleOne(part.id)}
                    title={`Нажмите для замены: ${part.wrong} → ${part.fix}`}
                  >
                    {part.wrong}
                  </button>
                );
              })}
            </div>

            <div className="demo-widget-foot">
              <span className="meta-text">
                {allFixed ? 'Кликните по слову, чтобы отменить' : 'Кликните по подчёркнутому слову'}
              </span>
              <div style={{ display: 'flex', gap: '6px' }}>
                <button type="button" className="btn btn-secondary btn-sm" onClick={toggleAll}>
                  {allFixed ? 'Сбросить' : 'Исправить'}
                </button>
                <button type="button" className="btn btn-ghost btn-sm" onClick={openScenarioInEditor}>
                  В редактор →
                </button>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="cards-grid-2x2" aria-label="Возможности системы">
        <article className="feature-tile">
          <div className="feature-tile-head">
            <div className="feature-icon" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                <circle cx="11" cy="11" r="7" stroke="currentColor" strokeWidth="2" />
                <path d="M20 20L16.5 16.5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
              </svg>
            </div>
            <div>
              <h2 className="feature-tile-title">Опечатки и раскладка</h2>
              <p className="feature-tile-desc">
                Находит случайные промахи по соседним клавишам, пропущенные или перепутанные буквы.
              </p>
            </div>
          </div>
          <div className="feature-preview-pill">
            <span>
              <span className="token-wrong">лекцыю</span> → <span className="token-fix">лекцию</span>
            </span>
            <span className="meta-text">Орфография</span>
          </div>
        </article>

        <article className="feature-tile">
          <div className="feature-tile-head">
            <div className="feature-icon" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                <path d="M4 7H20M4 12H14M4 17H11" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
              </svg>
            </div>
            <div>
              <h2 className="feature-tile-title">Падежи и смысл</h2>
              <p className="feature-tile-desc">
                Замечает неверные окончания, ошибки в «-тся/-ться» и слова, не подходящие по смыслу.
              </p>
            </div>
          </div>
          <div className="feature-preview-pill">
            <span>
              <span className="token-wrong">согласно приказа</span> →{' '}
              <span className="token-fix">согласно приказу</span>
            </span>
            <span className="meta-text">Грамматика</span>
          </div>
        </article>

        <article className="feature-tile">
          <div className="feature-tile-head">
            <div className="feature-icon" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                <path
                  d="M12 3L4 7V12C4 16.97 7.42 21.48 12 22.9C16.58 21.48 20 16.97 20 12V7L12 3Z"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <div>
              <h2 className="feature-tile-title">Умная проверка на ИИ</h2>
              <p className="feature-tile-desc">
                Сложные фразы проверяет SAGE FredT5 или модели Ollama, не перефразируя ваш стиль.
              </p>
            </div>
          </div>
          <div className="feature-preview-pill">
            <span>Точечные правки без искажения текста</span>
            <span className="badge badge-green" style={{ padding: '1px 8px' }}>локально</span>
          </div>
        </article>

        <article className="feature-tile">
          <div className="feature-tile-head">
            <div className="feature-icon" aria-hidden="true">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
                <path
                  d="M14 3H7C5.89543 3 5 3.89543 5 5V19C5 20.1046 5.89543 21 7 21H17C18.1046 21 19 20.1046 19 19V8L14 3Z"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinejoin="round"
                />
                <path d="M14 3V8H19" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />
              </svg>
            </div>
            <div>
              <h2 className="feature-tile-title">Документы Word и словарь</h2>
              <p className="feature-tile-desc">
                Загрузка .docx и .pdf перетаскиванием, экспорт исправленного файла и защита терминов.
              </p>
            </div>
          </div>
          <div className="feature-preview-pill">
            <span>Импорт .docx / .pdf и отчёт о правках</span>
            <span className="meta-text">Документы</span>
          </div>
        </article>
      </section>
    </div>
  );
}
