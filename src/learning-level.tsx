import { createContext, useContext, useId, useState, type PropsWithChildren } from 'react';
import { copy } from './copy.js';

export type LearningLevel = 'beginner' | 'advanced';

interface LearningLevelContextValue {
  level: LearningLevel;
  setLevel: (level: LearningLevel) => void;
}

const LearningLevelContext = createContext<LearningLevelContextValue | null>(null);

export function LearningLevelProvider({ children }: PropsWithChildren) {
  const [level, setLevel] = useState<LearningLevel>('beginner');

  return (
    <LearningLevelContext.Provider value={{ level, setLevel }}>
      {children}
    </LearningLevelContext.Provider>
  );
}

export function useLearningLevel(): LearningLevelContextValue {
  const context = useContext(LearningLevelContext);
  if (!context) throw new Error('useLearningLevel must be used inside LearningLevelProvider.');
  return context;
}

export function LearningLevelControl() {
  const { level, setLevel } = useLearningLevel();
  const id = useId();

  return (
    <fieldset className="learning-level-control">
      <legend>{copy.learningLevel.legend}</legend>
      {(['beginner', 'advanced'] as const).map((option) => (
        <label key={option}>
          <input
            checked={level === option}
            name={`explanation-level-${id}`}
            onChange={() => setLevel(option)}
            type="radio"
            value={option}
          />
          {copy.learningLevel[option]}
        </label>
      ))}
    </fieldset>
  );
}
