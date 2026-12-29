// Справочные правила орфографии для резервного офлайн-режима и стартовый словарь
export const INITIAL_RULES = [
  { wrong: 'пришол', fix: 'пришёл', type: 'Опечатка', cls: 'type-typo' },
  { wrong: 'лекцыю', fix: 'лекцию', type: 'Орфография', cls: '' },
  { wrong: 'тетрать', fix: 'тетрадь', type: 'Парная согласная', cls: 'type-typo' },
  { wrong: 'зделать', fix: 'сделать', type: 'Приставка с-/з-', cls: '' },
  { wrong: 'извените', fix: 'извините', type: 'Орфография', cls: 'type-typo' },
  { wrong: 'вобще', fix: 'вообще', type: 'Опечатка', cls: 'type-typo' },
  { wrong: 'улеце', fix: 'улице', type: 'Опечатка', cls: 'type-typo' },
  { wrong: 'снек', fix: 'снег', type: 'Согласная в конце слова', cls: 'type-typo' },
  { wrong: 'нибольшой', fix: 'небольшой', type: 'Безударная гласная', cls: 'type-typo' },
  { wrong: 'светет', fix: 'светит', type: 'Опечатка', cls: 'type-typo' },
  { wrong: 'сонце', fix: 'солнце', type: 'Непроизносимая согласная', cls: 'type-typo' },
  { wrong: 'дила', fix: 'дела', type: 'Опечатка', cls: 'type-typo' },
  { wrong: 'праходят', fix: 'проходят', type: 'Чередование гласной', cls: 'type-typo' },
  { wrong: 'уневерситете', fix: 'университете', type: 'Орфография', cls: 'type-typo' },
  { wrong: 'малако', fix: 'молоко', type: 'Опечатка', cls: 'type-typo' },
  { wrong: 'превет', fix: 'привет', type: 'Опечатка', cls: 'type-typo' },
  { wrong: 'пагода', fix: 'погода', type: 'Безударная гласная', cls: 'type-typo' },
];

export const DEFAULT_DICTIONARY = [
  'FastAPI',
  'Python',
  'React',
  'SymSpell',
  'Ollama',
];
