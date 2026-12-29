import React, { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { formatDuration } from '../services/format';
import {
  clearHistoryApi,
  getAnalyticsApi,
  getEffectiveUserId,
  getHistoryApi,
} from '../services/api';

const MODE_NAMES = {
  hybrid: 'Умный',
  stats: 'Словарный',
  fast: 'Быстрый',
  llm: 'Нейросеть',
};

export default function HistoryPage({ onSelectText }) {
  const navigate = useNavigate();
  const [userId, setUserId] = useState(getEffectiveUserId());
  const [records, setRecords] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [isDbConnected, setIsDbConnected] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');

  useEffect(() => {
    let active = true;
    async function syncLoad(uid) {
      try {
        const [hist, stat] = await Promise.all([
          getHistoryApi(uid),
          getAnalyticsApi(uid).catch(() => null),
        ]);
        if (!active) return;
        setRecords(hist);
        setAnalytics(stat);
        setIsDbConnected(true);
      } catch {
        if (!active) return;
        setIsDbConnected(false);
        setRecords([]);
        setAnalytics(null);
      } finally {
        if (active) setLoading(false);
      }
    }

    syncLoad(userId);
    function onAuthChange() {
      setUserId(getEffectiveUserId());
    }
    window.addEventListener('gramota_auth_change', onAuthChange);
    return () => {
      active = false;
      window.removeEventListener('gramota_auth_change', onAuthChange);
    };
  }, [userId]);

  async function handleClear() {
    try {
      await clearHistoryApi(userId);
      setRecords([]);
      const stat = await getAnalyticsApi(userId).catch(() => null);
      setAnalytics(stat);
    } catch {
      setRecords([]);
    }
  }

  const filteredRecords = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return records;
    return records.filter((r) => (r.text || '').toLowerCase().includes(q));
  }, [records, searchQuery]);

  return (
    <section className="panel">
      <div className="panel-header">
        <div className="panel-title">
          <span>История проверок</span>
          <span className={isDbConnected ? 'badge badge-green' : 'badge'}>
            {isDbConnected ? 'Синхронизировано' : 'Офлайн'}
          </span>
        </div>
        <div className="toolbar-group">
          {records.length > 0 && (
            <input
              type="search"
              className="input-field"
              style={{ width: '220px', padding: '6px 10px', fontSize: '13px' }}
              placeholder="Поиск в истории..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              aria-label="Поиск по истории проверок"
            />
          )}
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={handleClear}
            disabled={records.length === 0}
          >
            Очистить историю
          </button>
        </div>
      </div>

      {analytics && analytics.total_sessions > 0 && (
        <div className="history-summary-line">
          <div className="summary-metrics-inline">
            <span className="summary-metric-item">
              Проверок: <strong>{analytics.total_sessions}</strong>
            </span>
            <span className="summary-metric-item">
              Проверено слов: <strong>{analytics.total_words}</strong>
            </span>
            <span className="summary-metric-item">
              Принято правок: <strong>{analytics.accepted_errors} из {analytics.total_errors}</strong>
            </span>
          </div>
        </div>
      )}

      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th style={{ width: '155px' }}>Дата</th>
              <th>Текст</th>
              <th style={{ width: '115px' }}>Режим</th>
              <th style={{ width: '95px' }}>Время</th>
              <th style={{ width: '120px' }}>Результат</th>
              <th style={{ width: '110px' }}>Действие</th>
            </tr>
          </thead>
          <tbody>
            {loading ? (
              <tr>
                <td colSpan={6} style={{ textAlign: 'center', padding: '28px' }}>
                  Загрузка истории проверок...
                </td>
              </tr>
            ) : filteredRecords.length === 0 ? (
              <tr>
                <td colSpan={6} style={{ textAlign: 'center', padding: '28px' }}>
                  {records.length === 0
                    ? 'История пуста. Выполните проверку текста в редакторе.'
                    : `По запросу «${searchQuery}» ничего не найдено.`}
                </td>
              </tr>
            ) : (
              filteredRecords.map((r) => (
                <tr key={r.id}>
                  <td className="meta-text">{r.date}</td>
                  <td style={{ color: 'var(--text-primary)' }}>
                    {r.text.length > 120 ? `${r.text.slice(0, 120)}…` : r.text}
                  </td>
                  <td>
                    <span className="badge">{MODE_NAMES[r.mode] || r.mode}</span>
                  </td>
                  <td className="meta-text">{formatDuration(r.exec_time_ms)}</td>
                  <td>
                    {r.errors_count > 0 ? (
                      <span style={{ color: 'var(--err-spelling)', fontWeight: 500 }}>
                        {r.errors_count} замеч.
                      </span>
                    ) : (
                      <span style={{ color: 'var(--ok-green)', fontWeight: 500 }}>
                        Без ошибок
                      </span>
                    )}
                  </td>
                  <td>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => {
                        if (onSelectText) onSelectText(r.text);
                        navigate('/check');
                      }}
                    >
                      В редактор
                    </button>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
