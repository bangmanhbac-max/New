import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type FC,
  type ReactNode,
} from 'react';
import { AUTH_STAFF_KEY, AUTH_TOKEN_KEY, api, getStoredToken } from '@/lib/api';

export interface StaffProfile {
  id: string;
  fullName: string;
  role: 'doctor' | 'nurse' | 'admin';
  department: string;
  licenseNumber?: string | null;
}

interface AuthContextValue {
  token: string | null;
  staff: StaffProfile | null;
  isAuthenticated: boolean;
  isInitializing: boolean;
  loginWithSession: (token: string, staff: StaffProfile) => void;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

function loadStoredStaff(): StaffProfile | null {
  try {
    const raw = sessionStorage.getItem(AUTH_STAFF_KEY);
    return raw ? (JSON.parse(raw) as StaffProfile) : null;
  } catch {
    return null;
  }
}

export const AuthProvider: FC<{ children: ReactNode }> = ({ children }) => {
  const [token, setToken] = useState<string | null>(() => getStoredToken());
  const [staff, setStaff] = useState<StaffProfile | null>(() => loadStoredStaff());
  const [isInitializing, setIsInitializing] = useState<boolean>(() => Boolean(getStoredToken()));

  const clearSession = useCallback(() => {
    sessionStorage.removeItem(AUTH_TOKEN_KEY);
    sessionStorage.removeItem(AUTH_STAFF_KEY);
    setToken(null);
    setStaff(null);
  }, []);

  const loginWithSession = useCallback((newToken: string, newStaff: StaffProfile) => {
    sessionStorage.setItem(AUTH_TOKEN_KEY, newToken);
    sessionStorage.setItem(AUTH_STAFF_KEY, JSON.stringify(newStaff));
    setToken(newToken);
    setStaff(newStaff);
    setIsInitializing(false);
  }, []);

  // Verify existing session token on app boot
  useEffect(() => {
    let active = true;
    const stored = getStoredToken();
    if (!stored) {
      setIsInitializing(false);
      return;
    }

    api
      .get<{ staff: StaffProfile }>('/auth/me')
      .then((res) => {
        if (!active) return;
        if (res.data?.staff) {
          setStaff(res.data.staff);
          sessionStorage.setItem(AUTH_STAFF_KEY, JSON.stringify(res.data.staff));
        } else {
          clearSession();
        }
      })
      .catch(() => {
        if (active) clearSession();
      })
      .finally(() => {
        if (active) setIsInitializing(false);
      });

    return () => {
      active = false;
    };
  }, [clearSession]);

  // Listen for 401 unauthorized events from Axios interceptor
  useEffect(() => {
    const onUnauthorized = () => clearSession();
    window.addEventListener('emr:unauthorized', onUnauthorized);
    return () => window.removeEventListener('emr:unauthorized', onUnauthorized);
  }, [clearSession]);

  return (
    <AuthContext.Provider
      value={{
        token,
        staff,
        isAuthenticated: Boolean(token && staff),
        isInitializing,
        loginWithSession,
        logout: clearSession,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return ctx;
}
