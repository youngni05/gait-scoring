/** 05 이전 결과 목록 · 05-1 이전 결과 없음 */
import { useEffect, useRef, useState } from 'react';
import { PageError, PageLoading, TopBar } from '../components/layout';
import { ChevronRightIcon, SortIcon, TrashIcon, TriangleAlertIcon, UserIcon, VideoIcon } from '../components/icons';
import { dataSource, fmtDate, fmtWeekday, type ResultRecord, type ResultSort } from '../data';
import { useNavigate, useParams } from '../router';
import { useAsync } from '../session';
import { NotFound } from './NotFound';
import { formatMetric } from '../metric-format';

export function ResultListPage() {
  const { subjectId = '' } = useParams();
  const navigate = useNavigate();
  const [offset, setOffset] = useState(0);
  const [sort, setSort] = useState<ResultSort>('newest');
  const [selected, setSelected] = useState<ResultRecord | null>(null);
  const { data, loading, error, reload } = useAsync(
    (signal) => Promise.all([dataSource.getSubject(subjectId, signal), dataSource.listResultPage(subjectId, offset, signal, sort)]),
    [subjectId, offset, sort],
  );
  const back = () => navigate(`/subjects/${subjectId}`);
  if (loading && !data) return <PageLoading title="이전 결과" nav="back" onNav={back} />;
  if (error || !data) return <PageError title="이전 결과" onNav={back} onRetry={reload} />;
  const [subject, page] = data;
  const records = page.items;
  if (!subject) return <NotFound />;
  if (subject.id !== subjectId) return <PageLoading title="이전 결과" nav="back" onNav={back} />;
  const appliedSort = page.sort ?? 'newest';


  if (page.total === 0) {
    return (
      <div className="screen">
        <TopBar title="이전 결과" nav="back" onNav={back} subject={subject} sticky={false} />
        <section className="empty">
          <div className="empty-icon" style={{ background: 'var(--card)', border: '1px solid var(--border)', color: 'var(--fg-40)' }}>
            <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" aria-hidden="true">
              <path d="M6 14l1.5-3a2 2 0 011.8-1H20a1 1 0 011 1.3l-1.6 6.2A2 2 0 0117.5 19H4a2 2 0 01-2-2V5a2 2 0 012-2h4l2 3h7a2 2 0 012 2v2" />
            </svg>
          </div>
          <h2>아직 분석 기록이 없습니다</h2>
          <p>
            {subject.name} 님의 보행 영상을 분석하면
            <br />
            이곳에 결과가 최신순으로 표시됩니다.
          </p>
          <button className="btn btn-primary" style={{ marginTop: 40 }} onClick={() => navigate(`/subjects/${subject.id}/analyze`)}>
            <VideoIcon /> 새 보행 영상 분석
          </button>
        </section>
      </div>
    );
  }

  return (
    <div className="screen" style={{ paddingBottom: 40 }}>
      <TopBar title="이전 결과" nav="back" onNav={back} subject={subject} />

      <div style={{ padding: '20px 20px 12px', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <p style={{ fontSize: 'var(--text-body)', fontWeight: 700 }}>
          분석 기록 <span className="primary">{page.total}건</span>
        </p>
        <label className="record-sort">
          <SortIcon size={16} />
          <select aria-label="결과 정렬" aria-describedby={page.sort ? undefined : 'result-sort-note'} value={appliedSort} onChange={event => {
            setSort(event.target.value === 'oldest' ? 'oldest' : 'newest');
            setOffset(0);
          }}>
            <option value="newest">최신순</option>
            <option value="oldest" disabled={!page.sort}>오래된 순</option>
          </select>
        </label>
      </div>
      {!page.sort && <p id="result-sort-note" className="muted" style={{ margin: '0 20px 12px' }}>현재 서버에서는 최신순으로만 조회할 수 있습니다.</p>}

      <ul className="record-cards" aria-busy={loading}>
        {records.map((r, i) => {
          const isLatest = page.offset + i === (appliedSort === 'newest' ? 0 : page.total - 1);
          const partial = Object.keys(r.missing).length > 0;
          const gap = r.stepTimeGapSeconds;
          const hasGapMetric = gap !== undefined;
          const metricValue = hasGapMetric ? gap : r.symmetry;
          return (
            <li key={r.id} className="record-item">
              <button
                className="record-btn"
                data-latest={isLatest || undefined}
                onClick={() => navigate(`/subjects/${subject.id}/results/${r.id}`)}
              >
                <div className="record-heading">
                  <div className="record-identity">
                    <p style={{ fontSize: 'var(--text-heading)', fontWeight: 800 }}>
                      {r.measuredAt && (r.dateBasis === 'analysis_start' ? '분석 시작일 ' : r.dateBasis ? '촬영일 ' : '')}{fmtDate(r.measuredAt)}{' '}
                      <span style={{ fontSize: 'var(--text-body)', fontWeight: 600 }} className="muted">{fmtWeekday(r.measuredAt)}</span>
                    </p>
                    <p style={{ fontSize: 'var(--text-caption)', marginTop: 2 }} className="muted">{r.serverState === 'pending' ? '팀 서버 분석 대기·진행 중' : r.serverState === 'failed' ? '서버 분석 실패' : r.fileName}</p>
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', justifyContent: 'flex-end' }}>
                    {isLatest && <span className="pill pill-primary">최신</span>}
                    {partial && (
                      <span className="pill pill-warn"><TriangleAlertIcon size={14} />일부 결과 누락</span>
                    )}
                  </div>
                </div>
                <div className="metric-grid3" style={{ marginTop: 16 }}>
                  <div>
                    <p className="k">GDI</p>
                    <p className={`v ${r.gdi === null ? 'none' : ''}`}>{formatMetric(r.gdi, 1)}</p>
                  </div>
                  <div>
                    <p className="k">케이던스</p>
                    <p className={`v ${r.cadence === null ? 'none' : ''}`}>
                      {formatMetric(r.cadence, 0)}
                      {r.cadence !== null && <small>걸음/분</small>}
                    </p>
                  </div>
                  <div>
                    <p className="k">{hasGapMetric ? '좌우 걸음 시간 차' : '좌우 대칭'}</p>
                    <p className={`v ${metricValue === null ? 'none' : ''}`}>
                      {formatMetric(metricValue, hasGapMetric ? 2 : 1)}
                      {typeof gap === 'number' && <small>초</small>}
                    </p>
                  </div>
                </div>
                <div style={{ marginTop: 12, display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 'var(--text-caption)', color: 'var(--fg-70)' }}>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <UserIcon size={15} /> {r.dateBasis === 'analysis_start' ? '분석 시작 당시' : '촬영 당시'} {r.ageAtCapture===null?'나이 미확인':r.ageAtCapture+'세'} · {r.heightAtCapture===null?'키 미확인':r.heightAtCapture+'cm'}
                  </span>
                  {isLatest ? (
                    <span className="primary" style={{ fontWeight: 700, display: 'inline-flex', alignItems: 'center', gap: 2 }}>
                      결과지 보기 <ChevronRightIcon size={14} />
                    </span>
                  ) : (
                    <ChevronRightIcon size={18} className="chev" />
                  )}
                </div>
              </button>
              {r.serverState !== 'legacy' && <button type="button" className="icon-btn record-trash" title="기록 삭제"
                aria-label={`${fmtDate(r.measuredAt)} ${r.fileName} 기록 삭제`}
                aria-haspopup="dialog" onClick={() => setSelected(r)}>
                <TrashIcon size={19} />
              </button>}
            </li>
          );
        })}
      </ul>
      {selected && <DeleteRecordDialog record={selected} onCancel={() => setSelected(null)}
        onDelete={async () => {
          await dataSource.deleteResult(subjectId, selected.id);
          setSelected(null);
          if (records.length === 1 && offset > 0) setOffset(Math.max(0, offset - 20));
          else reload();
        }} />}
      <nav aria-label="결과 목록 페이지" className="record-pagination">
        <button className="btn btn-outline" disabled={loading || page.offset === 0} onClick={()=>setOffset(Math.max(0,page.offset-20))}>이전 페이지</button>
        <span>{Math.floor(page.offset/20)+1} / {Math.max(1,Math.ceil(page.total/20))}</span>
        <button className="btn btn-outline" disabled={loading || page.offset+20 >= page.total} onClick={()=>setOffset(page.offset+20)}>다음 페이지</button>
      </nav>
    </div>
  );
}

function DeleteRecordDialog({ record, onCancel, onDelete }: {
  record: ResultRecord; onCancel: () => void; onDelete: () => Promise<void>;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const el = dialog.current!;
    el.showModal();
    return () => el.close();
  }, []);
  async function confirm() {
    if (busy) return;
    setBusy(true);
    setFailed(false);
    try { await onDelete(); }
    catch { setFailed(true); setBusy(false); }
  }
  return <dialog ref={dialog} className="sheet record-delete-sheet" aria-labelledby="delete-record-title"
    aria-describedby="delete-record-note" onCancel={e => { e.preventDefault(); if (!busy) onCancel(); }}>
    <div className="grip" />
    <h2 id="delete-record-title">이 기록을 삭제할까요?</h2>
    <div className="record-delete-target">
      <VideoIcon size={22} />
      <div><b>{fmtDate(record.measuredAt)}</b><p>{record.fileName}</p></div>
    </div>
    <p id="delete-record-note">{record.serverState ? '삭제하면 팀 전체 기기의 기록과 지난 방문 비교에서 사라집니다.' : '삭제하면 지난 기록 비교에서 제외됩니다.'}</p>
    {failed && <p role="alert" className="field-error">삭제하지 못했습니다. 다시 시도해 주세요.</p>}
    <div className="record-delete-actions">
      <button type="button" className="btn btn-outline" disabled={busy} onClick={onCancel}>취소</button>
      <button type="button" className="btn record-delete-confirm" disabled={busy} onClick={confirm}>
        {busy ? '삭제 중…' : '기록 삭제'}
      </button>
    </div>
  </dialog>;
}
