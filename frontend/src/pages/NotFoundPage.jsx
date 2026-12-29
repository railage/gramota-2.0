import React from 'react';
import { useNavigate } from 'react-router-dom';

export default function NotFoundPage() {
  const navigate = useNavigate();

  return (
    <div className="panel" style={{ maxWidth: '480px', margin: '48px auto' }}>
      <div className="panel-body" style={{ textAlign: 'center', padding: '40px 24px' }}>
        <div
          style={{
            fontSize: '56px',
            fontWeight: 700,
            lineHeight: 1,
            color: 'var(--accent)',
            marginBottom: '12px',
          }}
        >
          404
        </div>
        <h1 style={{ fontSize: '20px', fontWeight: 600, marginBottom: '10px' }}>
          Страница не найдена
        </h1>
        <p style={{ color: 'var(--text-secondary)', fontSize: '14px', marginBottom: '24px' }}>
          Такого адреса не существует. Вернитесь на главную страницу или перейдите в редактор.
        </p>
        <button type="button" className="btn btn-primary" onClick={() => navigate('/')}>
          На главную
        </button>
      </div>
    </div>
  );
}
