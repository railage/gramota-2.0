import React, { useState, useEffect } from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import { getCurrentUser, getUserDisplayName, logoutUser } from '../services/api';

export default function Header() {
  const [userMenuOpen, setUserMenuOpen] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [user, setUser] = useState(getCurrentUser());
  const navigate = useNavigate();

  useEffect(() => {
    function handleAuthChange() {
      setUser(getCurrentUser());
    }
    window.addEventListener('gramota_auth_change', handleAuthChange);

    function handleClickOutside(e) {
      if (!e.target.closest('.user-menu-wrap')) {
        setUserMenuOpen(false);
      }
      if (!e.target.closest('.mobile-menu-toggle') && !e.target.closest('.mobile-drawer')) {
        setMobileMenuOpen(false);
      }
    }
    document.addEventListener('click', handleClickOutside);
    return () => {
      window.removeEventListener('gramota_auth_change', handleAuthChange);
      document.removeEventListener('click', handleClickOutside);
    };
  }, []);

  const displayName = getUserDisplayName(user);

  return (
    <header className="site-header">
      <div className="header-inner">
        <NavLink to="/" className="brand-link" onClick={() => setMobileMenuOpen(false)}>
          <div className="brand-mark" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
              <path
                d="M5 7H17M5 12H13M5 17H10"
                stroke="#EDF2EE"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
              <path
                d="M13.5 16.5L16.2 19.2L21 13.5"
                stroke="#22C55E"
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
          <span className="brand-name">Gramota</span>
        </NavLink>

        <nav className="desktop-nav" aria-label="Основная навигация">
          <NavLink to="/" className={({ isActive }) => (isActive ? 'nav-link active' : 'nav-link')} end>
            Главная
          </NavLink>
          <NavLink to="/check" className={({ isActive }) => (isActive ? 'nav-link active' : 'nav-link')}>
            Редактор
          </NavLink>
          <NavLink to="/history" className={({ isActive }) => (isActive ? 'nav-link active' : 'nav-link')}>
            История
          </NavLink>
          <NavLink to="/dictionary" className={({ isActive }) => (isActive ? 'nav-link active' : 'nav-link')}>
            Словарь
          </NavLink>
          <NavLink to="/about" className={({ isActive }) => (isActive ? 'nav-link active' : 'nav-link')}>
            О системе
          </NavLink>
        </nav>

        <div className="header-actions">
          {!user ? (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => navigate('/auth')}
            >
              Войти
            </button>
          ) : (
            <div className="user-menu-wrap">
              <button
                type="button"
                className="user-badge-btn"
                onClick={(e) => {
                  e.stopPropagation();
                  setUserMenuOpen(!userMenuOpen);
                  setMobileMenuOpen(false);
                }}
                aria-expanded={userMenuOpen}
                aria-label="Аккаунт"
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <circle cx="12" cy="8" r="4" stroke="#22C55E" strokeWidth="1.9" />
                  <path
                    d="M5 20C5 16.6863 8.13401 14 12 14C15.866 14 19 16.6863 19 20"
                    stroke="#EDF2EE"
                    strokeWidth="1.9"
                    strokeLinecap="round"
                  />
                </svg>
                <span className="user-badge-name">{displayName}</span>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path
                    d="M6 9L12 15L18 9"
                    stroke="#A9B8AF"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </button>

              {userMenuOpen && (
                <div className="user-dropdown" role="menu">
                  <div className="user-dropdown-head">
                    <div className="user-dropdown-name">{displayName}</div>
                    <div className="user-dropdown-sub">{user.email}</div>
                  </div>
                  <button
                    type="button"
                    className="dropdown-item-btn"
                    onClick={() => {
                      navigate('/history');
                      setUserMenuOpen(false);
                    }}
                  >
                    История проверок
                  </button>
                  <button
                    type="button"
                    className="dropdown-item-btn"
                    onClick={() => {
                      navigate('/dictionary');
                      setUserMenuOpen(false);
                    }}
                  >
                    Личный словарь
                  </button>
                  <button
                    type="button"
                    className="dropdown-item-btn danger"
                    onClick={() => {
                      logoutUser();
                      setUserMenuOpen(false);
                    }}
                  >
                    Выйти
                  </button>
                </div>
              )}
            </div>
          )}

          <button
            type="button"
            className="mobile-menu-toggle"
            onClick={(e) => {
              e.stopPropagation();
              setMobileMenuOpen(!mobileMenuOpen);
              setUserMenuOpen(false);
            }}
            aria-label="Открыть меню"
            aria-expanded={mobileMenuOpen}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              {mobileMenuOpen ? (
                <path
                  d="M6 6L18 18M18 6L6 18"
                  stroke="#EDF2EE"
                  strokeWidth="2"
                  strokeLinecap="round"
                />
              ) : (
                <path
                  d="M4 7H20M4 12H20M4 17H20"
                  stroke="#EDF2EE"
                  strokeWidth="2"
                  strokeLinecap="round"
                />
              )}
            </svg>
          </button>
        </div>
      </div>

      {mobileMenuOpen && (
        <div className="mobile-drawer">
          <NavLink to="/" className="nav-link" onClick={() => setMobileMenuOpen(false)} end>
            Главная
          </NavLink>
          <NavLink to="/check" className="nav-link" onClick={() => setMobileMenuOpen(false)}>
            Редактор
          </NavLink>
          <NavLink to="/history" className="nav-link" onClick={() => setMobileMenuOpen(false)}>
            История
          </NavLink>
          <NavLink to="/dictionary" className="nav-link" onClick={() => setMobileMenuOpen(false)}>
            Словарь
          </NavLink>
          <NavLink to="/about" className="nav-link" onClick={() => setMobileMenuOpen(false)}>
            О системе
          </NavLink>
        </div>
      )}
    </header>
  );
}
