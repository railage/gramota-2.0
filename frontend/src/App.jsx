import React, { useState, useEffect } from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';

import Header from './components/Header';
import HomePage from './pages/HomePage';
import CheckPage from './pages/CheckPage';
import HistoryPage from './pages/HistoryPage';
import DictionaryPage from './pages/DictionaryPage';
import AboutPage from './pages/AboutPage';
import AuthPage from './pages/AuthPage';
import NotFoundPage from './pages/NotFoundPage';

import { DEFAULT_DICTIONARY } from './constants/rules';
import {
  getDictionaryApi,
  addWordApi,
  removeWordApi,
  getCurrentUser,
  getEffectiveUserId,
} from './services/api';

const DEFAULT_DRAFT =
  'Студент пришол на лекцыю и хочет научится программировать. Согласно приказа ректора красивая девушка читает сложный задачу. Если пойдет дождь мы останемся дома.';

function getInitialActiveText() {
  try {
    const saved = localStorage.getItem('gramota_draft_text');
    if (typeof saved === 'string' && saved.trim()) return saved;
  } catch {
    // игнорируем ошибки localStorage
  }
  return DEFAULT_DRAFT;
}

export default function App() {
  const [currentUser, setCurrentUser] = useState(getCurrentUser());
  const [dictionary, setDictionary] = useState(DEFAULT_DICTIONARY);
  const [isDbConnected, setIsDbConnected] = useState(false);
  const [activeText, setActiveText] = useState(getInitialActiveText);

  const effectiveUserId = currentUser?.id || 1;

  useEffect(() => {
    let active = true;
    async function loadUserDict(uid) {
      try {
        const words = await getDictionaryApi(uid);
        if (!active) return;
        if (words && words.length > 0) {
          setDictionary(words);
        } else if (uid === 1) {
          setDictionary(DEFAULT_DICTIONARY);
        } else {
          setDictionary([]);
        }
        setIsDbConnected(true);
      } catch {
        if (!active) return;
        setIsDbConnected(false);
        try {
          const local = localStorage.getItem(`gramota_dict_${uid}`);
          if (local) {
            setDictionary(JSON.parse(local));
            return;
          }
        } catch {
          // игнорируем ошибку чтения кэша
        }
        setDictionary(uid === 1 ? DEFAULT_DICTIONARY : []);
      }
    }

    loadUserDict(effectiveUserId);

    function onAuthChange() {
      setCurrentUser(getCurrentUser());
    }

    window.addEventListener('gramota_auth_change', onAuthChange);
    return () => {
      active = false;
      window.removeEventListener('gramota_auth_change', onAuthChange);
    };
  }, [effectiveUserId]);

  async function addWords(wordsOrInput) {
    const items = Array.isArray(wordsOrInput)
      ? wordsOrInput
      : String(wordsOrInput || '').split(/[\n,;]+/);

    const existingLower = new Set(dictionary.map((w) => w.toLowerCase()));
    const toAdd = [];
    for (const raw of items) {
      const clean = raw.trim();
      if (clean && !existingLower.has(clean.toLowerCase())) {
        existingLower.add(clean.toLowerCase());
        toAdd.push(clean);
      }
    }
    if (toAdd.length === 0) return 0;

    const uid = getEffectiveUserId();
    const updated = [...dictionary, ...toAdd];
    setDictionary(updated);
    try {
      localStorage.setItem(`gramota_dict_${uid}`, JSON.stringify(updated));
    } catch {
      // игнорируем ошибку localStorage
    }

    for (const clean of toAdd) {
      try {
        await addWordApi(clean, 'термин', uid);
        setIsDbConnected(true);
      } catch {
        // локальный режим при офлайне
      }
    }
    return toAdd.length;
  }

  async function addWord(word) {
    return await addWords([word]);
  }

  async function removeWord(word) {
    const uid = getEffectiveUserId();
    const updated = dictionary.filter((w) => w !== word);
    setDictionary(updated);
    try {
      localStorage.setItem(`gramota_dict_${uid}`, JSON.stringify(updated));
    } catch {
      // игнорируем ошибку localStorage
    }
    try {
      await removeWordApi(word, uid);
      setIsDbConnected(true);
    } catch {
      // локальный режим при офлайне
    }
  }

  return (
    <BrowserRouter>
      <Header />
      <main>
        <Routes>
          <Route path="/" element={<HomePage onTryText={setActiveText} />} />
          <Route
            path="/check"
            element={
              <CheckPage
                dictionary={dictionary}
                addToDictionary={addWord}
                activeText={activeText}
                setActiveText={setActiveText}
              />
            }
          />
          <Route path="/history" element={<HistoryPage onSelectText={setActiveText} />} />
          <Route
            path="/dictionary"
            element={
              <DictionaryPage
                dictionary={dictionary}
                onAddWord={addWords}
                onRemoveWord={removeWord}
                isDbConnected={isDbConnected}
              />
            }
          />
          <Route path="/about" element={<AboutPage />} />
          <Route path="/auth" element={<AuthPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Routes>
      </main>
    </BrowserRouter>
  );
}
