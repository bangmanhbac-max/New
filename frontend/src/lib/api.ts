import axios from 'axios';

export const AUTH_TOKEN_KEY = 'emr_staff_token';
export const AUTH_STAFF_KEY = 'emr_staff_profile';

export const api = axios.create({
  baseURL: '/api',
  headers: {
    'Content-Type': 'application/json',
  },
});

export function getStoredToken(): string | null {
  try {
    return sessionStorage.getItem(AUTH_TOKEN_KEY);
  } catch {
    return null;
  }
}

api.interceptors.request.use((config) => {
  const token = getStoredToken();
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

api.interceptors.response.use(
  (response) => response,
  (error) => {
    const status = error?.response?.status;
    const url = String(error?.config?.url ?? '');
    const isAuthAttempt =
      url.includes('/auth/staff-login') ||
      url.includes('/auth/staff-bootstrap') ||
      url.includes('/auth/bootstrap-status');

    if (status === 401 && !isAuthAttempt) {
      window.dispatchEvent(new CustomEvent('emr:unauthorized'));
    }
    return Promise.reject(error);
  },
);
