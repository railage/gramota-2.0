import React from 'react';
import { useNavigate } from 'react-router-dom';

const ADVANTAGES = [
  {
    title: 'Приватная проверка на вашем ПК',
    desc: 'Файлы и черновики не уходят в интернет. База на 1,54 млн словоформ и локальные модели работают прямо у вас на компьютере.',
    badge: 'Без облака',
  },
  {
    title: 'Сохранение оформления Word',
    desc: 'Загружайте .docx и .pdf целиком — после исправления можно скачать готовый документ со структурой абзацев или отчёт о правках.',
    badge: '.docx и .pdf',
  },
  {
    title: 'Контроль стиля и терминов',
    desc: 'Помимо ошибок, система ищет повторы слов рядом, длинные фразы и штампы, а слова из вашего «Словаря» не трогает ни в одном падеже.',
    badge: 'Стиль + словарь',
  },
];

const MODES_GUIDE = [
  {
    name: 'Умный',
    badge: 'по умолчанию',
    isPrimary: true,
    desc: 'Сначала быстро срабатывают словарные и грамматические правила, затем сложные фразы допроверяет нейросеть.',
  },
  {
    name: 'Словарный',
    badge: 'без ИИ',
    desc: 'Мгновенная проверка опечаток, падежей и частых контекстных ошибок без нагрузки на процессор.',
  },
  {
    name: 'Быстрый',
    badge: 'опечатки',
    desc: 'Минимальный проход только по опечаткам — удобно для длинных черновиков, когда важна скорость.',
  },
  {
    name: 'Только нейросеть',
    badge: 'глубокий',
    desc: 'Каждое предложение прогоняется через выбранную модель с фильтром от перефразирования.',
  },
];

const MODELS_GUIDE = [
  {
    name: 'Qwen 2.5 3B',
    badge: 'рекомендуемая',
    isPrimary: true,
    desc: 'Самая сильная локальная модель для сложных предложений, падежей и расстановки знаков препинания.',
  },
  {
    name: 'SAGE FredT5-95M',
    badge: 'быстрая',
    desc: 'Специализированная русская модель — работает быстро на процессоре и хорошо ловит опечатки.',
  },
  {
    name: 'Gemma 2 2B',
    badge: 'Ollama',
    desc: 'Компактная модель Google для аккуратных точечных правок в длинных фразах.',
  },
  {
    name: 'Qwen 2.5 1.5B',
    badge: 'лёгкая',
    desc: 'Самый экономичный вариант для ноутбуков с ограниченной свободной памятью.',
  },
];

const SHORTCUTS = [
  { keys: 'Ctrl + Enter', text: 'Запустить проверку текста в редакторе' },
  { keys: '← / →', text: 'Переключаться между ошибками в «Подсветке»' },
  { keys: 'Enter / Del', text: 'Принять подсказку или пропустить выделенную ошибку' },
  { keys: 'Ctrl + Z', text: 'Отменить последнюю правку (шаг назад)' },
  { keys: 'Drag & Drop', text: 'Перетащите .docx, .pdf или .txt прямо в поле ввода' },
  { keys: 'Словарь', text: 'Добавляйте несколько терминов сразу через запятую' },
];

export default function AboutPage() {
  const navigate = useNavigate();

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <section className="panel">
        <div className="panel-header">
          <div className="panel-title">
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => navigate('/')}>
              ← Назад
            </button>
            <span>Как устроена Gramota</span>
          </div>
          <button type="button" className="btn btn-primary btn-sm" onClick={() => navigate('/check')}>
            Открыть редактор
          </button>
        </div>

        <div className="panel-body">
          <div className="about-pillars-3">
            {ADVANTAGES.map((item) => (
              <article key={item.title} className="about-pillar-card">
                <div className="about-pillar-top">
                  <h3>{item.title}</h3>
                  <span className="badge badge-green">{item.badge}</span>
                </div>
                <p>{item.desc}</p>
              </article>
            ))}
          </div>
        </div>
      </section>

      <div className="about-cards-2x2">
        <section className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <span>Какой режим выбрать?</span>
            </div>
          </div>
          <div className="panel-body">
            <div className="guide-list" style={{ marginTop: 0 }}>
              {MODES_GUIDE.map((m) => (
                <div key={m.name} className="guide-card-row">
                  <div className="guide-card-top">
                    <strong>{m.name}</strong>
                    <span className={m.isPrimary ? 'badge badge-green' : 'badge'}>
                      {m.badge}
                    </span>
                  </div>
                  <p>{m.desc}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <span>Локальные модели</span>
            </div>
          </div>
          <div className="panel-body">
            <div className="guide-list" style={{ marginTop: 0 }}>
              {MODELS_GUIDE.map((m) => (
                <div key={m.name} className="guide-card-row">
                  <div className="guide-card-top">
                    <strong>{m.name}</strong>
                    <span className={m.isPrimary ? 'badge badge-green' : 'badge'}>
                      {m.badge}
                    </span>
                  </div>
                  <p>{m.desc}</p>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>

      <section className="panel">
        <div className="panel-header">
          <div className="panel-title">
            <span>Быстрое управление в редакторе</span>
          </div>
          <span className="meta-text">Удобные клавиши и фишки</span>
        </div>
        <div className="panel-body">
          <div className="about-shortcuts-grid">
            {SHORTCUTS.map((sc) => (
              <div key={sc.keys} className="shortcut-item">
                <kbd className="kbd-chip">{sc.keys}</kbd>
                <span>{sc.text}</span>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
