import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App.js';
import { copy } from './copy.js';
import { LearningLevelProvider } from './learning-level.js';
import './styles.css';

document.title = copy.documentTitle;

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <LearningLevelProvider>
      <App />
    </LearningLevelProvider>
  </StrictMode>,
);
