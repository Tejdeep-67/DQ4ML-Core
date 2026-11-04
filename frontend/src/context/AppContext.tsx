import { createContext, useContext, useState } from 'react';
import type { ReactNode } from 'react';
import type { DatasetProfile } from '../types';

interface AppState {
  fileId: string | null;
  fileName: string | null;
  profile: DatasetProfile | null;
  setDatasetInfo: (fileId: string, fileName: string, profile: DatasetProfile) => void;
  clearDatasetInfo: () => void;
}

const AppContext = createContext<AppState | undefined>(undefined);

export const AppProvider = ({ children }: { children: ReactNode }) => {
  const [fileId, setFileId] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [profile, setProfile] = useState<DatasetProfile | null>(null);

  const setDatasetInfo = (id: string, name: string, prof: DatasetProfile) => {
    setFileId(id);
    setFileName(name);
    setProfile(prof);
  };

  const clearDatasetInfo = () => {
    setFileId(null);
    setFileName(null);
    setProfile(null);
  };

  return (
    <AppContext.Provider value={{ fileId, fileName, profile, setDatasetInfo, clearDatasetInfo }}>
      {children}
    </AppContext.Provider>
  );
};

export const useAppContext = () => {
  const context = useContext(AppContext);
  if (context === undefined) {
    throw new Error('useAppContext must be used within an AppProvider');
  }
  return context;
};
