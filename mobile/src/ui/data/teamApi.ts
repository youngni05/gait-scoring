import { ApiClient, normalizeBase } from '../../api/client';

const tokenKey = 'team-access-token';
const base = normalizeBase(import.meta.env.VITE_TEAM_API_BASE || location.origin + '/api');
const supportsBrowserSession = new URL(base).origin === location.origin && window.isSecureContext;
let accountId = '';
let sessionVersion = 0;

const legacyToken = () => sessionStorage.getItem(tokenKey) ?? '';
const usesBrowserSession = () => supportsBrowserSession && !legacyToken();

function clearSession() {
  sessionVersion++;
  accountId = '';
  sessionStorage.removeItem(tokenKey);
}

export const teamApi = new ApiClient(
  base,
  legacyToken,
  async (url, init) => {
    const headers = new Headers(init?.headers);
    const authenticated = headers.has('Authorization');
    const browserSession = usesBrowserSession();
    const version = sessionVersion;
    if (browserSession) {
      headers.delete('Authorization');
      headers.set('X-HappyWalk-Session', accountId || 'web');
    }
    const response = await fetch(url, { ...init, headers, credentials: browserSession ? 'same-origin' : 'omit' });
    if (response.status === 401 && authenticated && !init?.signal?.aborted && version === sessionVersion) {
      clearSession();
      window.dispatchEvent(new Event('team-session-expired'));
    }
    return response;
  },
);

export const shouldRestoreTeamSession = () => supportsBrowserSession || Boolean(legacyToken());

export async function restoreTeamSession(signal: AbortSignal) {
  const account = await teamApi.me(signal);
  signal.throwIfAborted();
  accountId = account.id;
  return account;
}

export async function loginTeamSession(username: string, password: string) {
  if (usesBrowserSession()) {
    accountId = (await teamApi.loginBrowserSession(username, password)).id;
  } else {
    sessionStorage.setItem(tokenKey, await teamApi.login(username, password));
  }
  sessionVersion++;
}

export async function logoutTeamSession() {
  if (usesBrowserSession()) await teamApi.logoutBrowserSession();
  clearSession();
}

export function teamAccountId(): string {
  if (accountId) return accountId;
  const part = legacyToken().split('.')[1];
  if (!part) throw Error('다시 로그인한 뒤 저장 요청을 복구해 주세요.');
  const user = JSON.parse(atob(part.replace(/-/g, '+').replace(/_/g, '/'))).sub;
  if (typeof user !== 'string' || !user) throw Error('로그인 정보를 확인할 수 없습니다.');
  return user;
}
