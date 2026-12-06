/** 02 대상자 목록 · 02-1 빈 상태 · 02-2 로딩 · 검색 결과 없음 */
import { useMemo, useState } from 'react';
import { Avatar } from '../components/layout';
import { AccountMenu } from '../components/AccountMenu';
import { LoadingMark } from '../components/brand';
import { ChevronRightIcon, ClearIcon, ClockIcon, PlusIcon, RotateIcon, SearchIcon, UserPlusIcon, UsersIcon } from '../components/icons';
import { ageOnDay, captureTimeValue, dataSource, displayDay, fmtBirth, fmtDate } from '../data';
import { allSubjects, matchesSubject, SubjectFilters } from '../components/SubjectFilters';
import { namesakeCodes } from '../data/namesakes';
import { useNavigate } from '../router';
import { useAsync } from '../session';

export function SubjectListPage() {
  const navigate = useNavigate();
  const [q, setQ] = useState('');
  const [filters, setFilters] = useState(allSubjects);
  const [order, setOrder] = useState('name');
  const { data, loading, error, reload } = useAsync((signal) => dataSource.listSubjects(signal), []);

  const [saved, setSaved] = useState<Record<string, boolean>>({});
  const [saving, setSaving] = useState<string | null>(null);
  const [favoriteError, setFavoriteError] = useState('');
  async function setFavorite(id: string, favorite: boolean) {
    setSaving(id);
    setFavoriteError('');
    try {
      await dataSource.setFavorite(id, favorite);
      setSaved(previous => ({ ...previous, [id]: favorite }));
    } catch {
      setFavoriteError('즐겨찾기를 저장하지 못했습니다. 다시 시도해 주세요.');
    } finally {
      setSaving(null);
    }
  }
  const list = data ?? [];
  const codes = useMemo(() => namesakeCodes(data ?? []), [data]);
  const empty = !loading && !error && list.length === 0;
  const keyword = q.trim();
  const searched = keyword ? list.filter(s => s.name.includes(keyword)) : list;
  const today = displayDay(new Date().toISOString());
  const sortByCapture = order === 'recent' || order === 'old';
  const shown = searched.filter(s => matchesSubject(s, filters, today)).sort((a, b) => {
    if (sortByCapture && !!a.latestCapturedAt !== !!b.latestCapturedAt) return a.latestCapturedAt ? -1 : 1;
    if (order === 'age' && !!a.birth !== !!b.birth) return a.birth ? -1 : 1;
    if (order === 'age' && a.birth && b.birth) {
      const difference = ageOnDay(b.birth, today) - ageOnDay(a.birth, today);
      if (difference) return difference;
    }
    const favoriteOrder = Number(!!b.isFavorite) - Number(!!a.isFavorite);
    if (favoriteOrder) return favoriteOrder;
    if (sortByCapture && a.latestCapturedAt && b.latestCapturedAt) {
      const difference = captureTimeValue(a.latestCapturedAt) - captureTimeValue(b.latestCapturedAt);
      if (difference) return order === 'old' ? difference : -difference;
    }
    return a.name.localeCompare(b.name, 'ko') || a.id.localeCompare(b.id);
  }).map(s => ({ ...s, isFavorite: saved[s.id] ?? s.isFavorite ?? false }));

  return (
    <div className={`screen ${empty ? '' : 'has-cta'}`}>
      <header className="topbar" style={{ padding: '24px 20px 16px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
          <h1 style={{ fontSize: '1.625rem', fontWeight: 800, letterSpacing: '-0.02em' }}>대상자 목록</h1>
          <AccountMenu />
        </div>
        <div className="input-wrap" style={{ marginTop: 16, opacity: loading || empty ? 0.5 : 1 }}>
          <span className="input-prefix"><SearchIcon size={20} /></span>
          <input
            type="search"
            className="input pad-left pad-right"
            style={{ borderRadius: 'var(--r-lg)' }}
            placeholder="이름으로 검색"
            aria-label="이름으로 검색"
            value={q}
            disabled={loading || empty}
            onChange={(e) => setQ(e.target.value)}
          />
          {q && (
            <button className="icon-btn input-action" style={{ width: 40, height: 40, top: 8 }} aria-label="검색어 지우기" onClick={() => setQ('')}>
              <ClearIcon />
            </button>
          )}
        </div>
        {!loading && !error && <div className="subject-tools">
          <strong role="status">총 {shown.length}명</strong>
          {!empty && <>
            <SubjectFilters value={filters} onApply={setFilters} subjects={searched} today={today} />
            <select aria-label="목록 정렬" value={order} onChange={e => setOrder(e.target.value)}>
              <option value="name">이름순</option>
              <option value="age">나이순</option>
              <option value="recent">최근 촬영 순</option>
              <option value="old">오래된 촬영 순</option>
            </select>
          </>}
        </div>}
      </header>

      {loading && (
        <>
          <p role="status" style={{ padding: '20px 20px 0', fontSize: 'var(--text-body)', fontWeight: 600, display: 'flex', alignItems: 'center', gap: 8 }} className="primary">
            <LoadingMark size={22} /> 대상자 목록을 불러오는 중입니다…
          </p>
          <ul className="subject-cards" aria-hidden="true">
            {[80, 96, 64, 80, 96].map((w, i) => (
              <li key={i} className="list-btn" style={{ pointerEvents: 'none' }}>
                <span className="skeleton" style={{ width: 48, height: 48 }} />
                <span style={{ flex: 1, display: 'grid', gap: 8 }}>
                  <span className="skeleton" style={{ width: w, height: 16 }} />
                  <span className="skeleton" style={{ width: 128, height: 14 }} />
                  <span className="skeleton" style={{ width: 96, height: 12 }} />
                </span>
              </li>
            ))}
          </ul>
        </>
      )}

      {!loading && Boolean(error) && (
        <section className="empty" role="alert">
          <h2>대상자 목록을 불러오지 못했습니다</h2>
          <p>인터넷 연결을 확인한 뒤 다시 시도해 주세요.</p>
          <button className="btn btn-outline" style={{ marginTop: 32 }} onClick={reload}>
            <RotateIcon /> 다시 불러오기
          </button>
        </section>
      )}

      {empty && (
        <section className="empty">
          <div className="empty-icon" style={{ background: 'var(--accent)', color: 'var(--primary)' }}>
            <UsersIcon size={44} />
            <span
              style={{ position: 'absolute', right: -4, bottom: -4, width: 40, height: 40, borderRadius: 999, background: 'var(--primary)', border: '4px solid #fff', color: '#fff', display: 'flex', alignItems: 'center', justifyContent: 'center' }}
            >
              <PlusIcon size={16} />
            </span>
          </div>
          <h2>등록된 대상자가 없습니다</h2>
          <p>대상자를 먼저 등록하면<br />보행 영상을 분석할 수 있습니다.</p>
          <button className="btn btn-primary" style={{ marginTop: 40 }} onClick={() => navigate('/subjects/new')}>
            <UserPlusIcon /> 대상자 등록
          </button>
        </section>
      )}

      {favoriteError && <p role="alert" style={{ padding: '12px 20px' }}>{favoriteError}</p>}
      {!loading && !error && shown.length > 0 && (
        <ul className="subject-cards">
          {shown.map((s, i) => (
            <li key={s.id} className="subject-card">
              <button className="list-btn" onClick={() => navigate(`/subjects/${s.id}`)}>
                <Avatar name={s.name} size="md" tone={i % 2 === 0 ? 'a' : 'b'} />
                <span style={{ flex: 1, minWidth: 0 }}>
                  <span style={{ display: 'block', fontSize: '1.125rem', fontWeight: 700 }}>{s.name}</span>
                  {codes.has(s.id) && (
                    <span style={{ display: 'block', overflowWrap: 'anywhere' }}>
                      생년월일 {fmtBirth(s.birth) || '미등록'}
                      {codes.get(s.id) && ` · 대상자 코드 ${codes.get(s.id)}`}
                    </span>
                  )}
                  <span style={{ display: 'block', marginTop: 2, fontSize: 'var(--text-body)', color: 'var(--fg-70)' }}>
                    {[s.sex,s.birth && ageOnDay(s.birth, today)+'세',s.heightCm && s.heightCm+'cm'].filter(Boolean).join(' · ') || '등록 정보 미확인'}
                  </span>
                  {s.latestCapturedAt ? (
                    <span className="primary" style={{ display: 'flex', alignItems: 'center', gap: 4, marginTop: 4, fontSize: 'var(--text-caption)', fontWeight: 600 }}>
                      <ClockIcon size={14} /> 최근 촬영일 {fmtDate(s.latestCapturedAt)}
                    </span>
                  ) : (
                    <span style={{ display: 'block', marginTop: 4, fontSize: 'var(--text-caption)', color: 'var(--fg-50)' }}>
                      {s.resultCount ? `촬영일 미확인 · 결과 ${s.resultCount}건` : '촬영일 미확인 · 분석 결과 없음'}
                    </span>
                  )}
                </span>
                <ChevronRightIcon size={18} className="chev" />
              </button>
              <button className="icon-btn favorite-btn" aria-label={s.name + ' 즐겨찾기'}
                aria-pressed={s.isFavorite} disabled={saving !== null}
                onClick={() => setFavorite(s.id, !s.isFavorite)}>
                <span aria-hidden="true">{s.isFavorite ? '★' : '☆'}</span>
              </button>
            </li>
          ))}
        </ul>
      )}

      {!loading && !error && !empty && shown.length === 0 && (
        <section style={{ padding: '64px 32px 0', textAlign: 'center' }}>
          <div style={{ width: 64, height: 64, margin: '0 auto', borderRadius: 999, background: 'var(--card)', color: 'var(--fg-40)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
            <SearchIcon size={26} />
          </div>
          <p style={{ marginTop: 20, fontSize: '1.125rem', fontWeight: 700 }}>{keyword ? '‘' + keyword + '’ 검색 결과가 없습니다' : '조건에 맞는 대상자가 없습니다'}</p>
          <button className="btn btn-outline" onClick={() => { setQ(''); setFilters(allSubjects); }}>검색어와 필터 지우기</button>
        </section>
      )}

      {!empty && (
        <div className="bottom-cta">
          <button className="btn btn-primary" disabled={loading} onClick={() => navigate('/subjects/new')}>
            <UserPlusIcon /> 대상자 등록
          </button>
        </div>
      )}
    </div>
  );
}
