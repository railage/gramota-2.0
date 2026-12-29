import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { authApi, getCurrentUser, getUserDisplayName, logoutUser } from '../services/api';

export default function AuthPage() {
  const navigate = useNavigate();
  const [user, setUser] = useState(getCurrentUser());
  const [tab, setTab] = useState('login');

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [name, setName] = useState('');
  const [savedMsg, setSavedMsg] = useState('');
  const [errorMsg, setErrorMsg] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    function handleAuthChange() {
      setUser(getCurrentUser());
    }
    window.addEventListener('gramota_auth_change', handleAuthChange);
    return () => window.removeEventListener('gramota_auth_change', handleAuthChange);
  }, []);

  async function handleSubmit(e) {
    e.preventDefault();
    setLoading(true);
    setErrorMsg('');
    setSavedMsg('');
    try {
      await authApi(email, password, tab === 'register' ? name : '');
      setSavedMsg('Вход выполнен. Переход в редактор...');
      setTimeout(() => navigate('/check'), 500);
    } catch (err) {
      setErrorMsg(err.message || 'Ошибка авторизации');
    } finally {
      setLoading(false);
    }
  }

  if (user) {
    const displayName = getUserDisplayName(user);
    return (
      <section className="panel" style={{ maxWidth: '460px', margin: '36px auto' }}>
        <div className="panel-header">
          <div className="panel-title">
            <span>Профиль</span>
          </div>
        </div>
        <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <div>
            <div style={{ fontSize: '18px', fontWeight: 600, color: 'var(--text-primary)' }}>
              {displayName}
            </div>
            <div className="meta-text" style={{ marginTop: '4px' }}>
              {user.email}
            </div>
          </div>

          <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
            <button type="button" className="btn btn-primary" onClick={() => navigate('/check')}>
              Перейти в редактор
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => logoutUser()}
            >
              Выйти из аккаунта
            </button>
          </div>
        </div>
      </section>
    );
  }

  return (
    <section className="panel" style={{ maxWidth: '460px', margin: '36px auto' }}>
      <div className="panel-header">
        <div className="panel-title">
          <button type="button" className="btn btn-ghost btn-sm" onClick={() => navigate('/')}>
            ← Назад
          </button>
          <span>{tab === 'login' ? 'Вход в аккаунт' : 'Регистрация'}</span>
        </div>
      </div>

      <div className="panel-body">
        <div style={{ marginBottom: '20px', display: 'flex' }}>
          <div className="segmented-control" style={{ width: '100%' }}>
            <button
              type="button"
              className={tab === 'login' ? 'seg-btn active' : 'seg-btn'}
              style={{ flex: 1 }}
              onClick={() => setTab('login')}
            >
              Вход
            </button>
            <button
              type="button"
              className={tab === 'register' ? 'seg-btn active' : 'seg-btn'}
              style={{ flex: 1 }}
              onClick={() => setTab('register')}
            >
              Регистрация
            </button>
          </div>
        </div>

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          {tab === 'register' && (
            <div>
              <label
                htmlFor="auth-name"
                style={{ display: 'block', fontSize: '13px', marginBottom: '6px', color: 'var(--text-secondary)' }}
              >
                Имя
              </label>
              <input
                id="auth-name"
                type="text"
                className="input-field"
                style={{ width: '100%' }}
                placeholder="Ваше имя"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
              />
            </div>
          )}

          <div>
            <label
              htmlFor="auth-email"
              style={{ display: 'block', fontSize: '13px', marginBottom: '6px', color: 'var(--text-secondary)' }}
            >
              Email
            </label>
            <input
              id="auth-email"
              type="email"
              className="input-field"
              style={{ width: '100%' }}
              placeholder="name@example.com"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
            />
          </div>

          <div>
            <label
              htmlFor="auth-password"
              style={{ display: 'block', fontSize: '13px', marginBottom: '6px', color: 'var(--text-secondary)' }}
            >
              Пароль
            </label>
            <input
              id="auth-password"
              type="password"
              className="input-field"
              style={{ width: '100%' }}
              placeholder="Введите пароль"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required={tab === 'register'}
            />
          </div>

          {errorMsg && (
            <div
              style={{
                padding: '10px 12px',
                background: 'var(--err-spelling-bg)',
                border: '1px solid rgba(248, 113, 113, 0.35)',
                color: 'var(--err-spelling)',
                fontSize: '13px',
                borderRadius: 'var(--radius-md)',
              }}
            >
              {errorMsg}
            </div>
          )}

          {savedMsg && (
            <div
              style={{
                padding: '10px 12px',
                background: 'var(--accent-tint)',
                border: '1px solid rgba(34, 197, 94, 0.4)',
                color: 'var(--ok-green)',
                fontSize: '13px',
                borderRadius: 'var(--radius-md)',
              }}
            >
              {savedMsg}
            </div>
          )}

          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? 'Проверка...' : tab === 'login' ? 'Войти' : 'Создать аккаунт'}
          </button>
        </form>
      </div>
    </section>
  );
}
