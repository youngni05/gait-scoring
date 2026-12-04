import { useEffect, useState } from 'react';
import { ApiError } from '../../api/client';
import { dataSource, isDemo, fmtDate, type Subject, type ResultRecord } from '../data';
import { createReportPdf, reportFilename } from '../report-pdf';
import { getDemo } from '../data/demo';
import { LoadingMark } from './brand';
import { CheckCircleIcon, CheckIcon, CloseIcon, FileIcon, RotateIcon } from './icons';

type Phase = 'preparing' | 'done' | 'fail';

function downloadGuidance(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status >= 500 && error.status < 600) {
      return '서버에서 결과를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.';
    }
    if (error.code === 'NETWORK' && navigator.onLine === false) {
      return '인터넷 연결을 확인한 뒤 다시 시도해 주세요.';
    }
  }
  return '다시 시도해 주세요.';
}

export function DownloadSheet({ record, subject, onClose }: { record: ResultRecord; subject: Subject; onClose: () => void }) {
  const [phase, setPhase] = useState<Phase>('preparing');
  const [attempt, setAttempt] = useState(0);
  const [guidance, setGuidance] = useState('');
  const [fileUrl, setFileUrl] = useState('');
  const fileName = reportFilename();

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    let url: string | undefined;
    async function prepare() {
      if (isDemo && getDemo().download === 'fail') throw Error('demo');
      const selected = await dataSource.getResult(subject.id, record.id, signal);
      if (!selected || selected.subjectId !== subject.id || selected.id !== record.id || selected.serverState === 'pending' || selected.serverState === 'failed') {
        throw Error('결과를 확인할 수 없습니다.');
      }
      const rows = await dataSource.listResults(subject.id, signal).catch(() => null);
      signal.throwIfAborted();
      const pdf = await createReportPdf(subject, selected, rows);
      signal.throwIfAborted();
      url = URL.createObjectURL(pdf);
      setFileUrl(url);
      const link = document.createElement('a');
      link.href = url;
      link.download = fileName;
      document.body.append(link);
      link.click();
      link.remove();
      setPhase('done');
    }
    setPhase('preparing');
    setFileUrl('');
    void prepare().catch(error => {
      if (!signal.aborted) {
        setGuidance(downloadGuidance(error));
        setPhase('fail');
      }
    });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [attempt, record.id, subject, fileName]);

  // 준비 중에는 바깥을 눌러도 닫히지 않게 한다(작업이 끝나기 전에 사라지는 혼란 방지).
  const closable = phase !== 'preparing';

  return (
    <>
      <div className="sheet-backdrop" onClick={closable ? onClose : undefined} />
      <section
        className="sheet"
        role={phase === 'fail' ? 'alert' : 'status'}
        aria-live="polite"
        aria-label="결과 다운로드"
      >
        <div className="grip" />
        <div style={{ paddingTop: 28, textAlign: 'center' }}>
          {phase === 'preparing' && (
            <>
              <span className="round-icon" style={{ background: 'var(--accent)', color: 'var(--primary)' }}>
                <LoadingMark size={40} />
              </span>
              <h2 style={{ marginTop: 16, fontSize: '1.3125rem', fontWeight: 800 }}>결과 파일을 준비하고 있습니다</h2>
              <p style={{ marginTop: 6, fontSize: 'var(--text-body)' }} className="muted">잠시만 기다려 주세요.</p>
            </>
          )}
          {phase === 'done' && (
            <>
              <span className="round-icon" style={{ background: 'rgb(23 191 99 / .15)', color: 'var(--ok)' }}>
                <CheckIcon size={28} />
              </span>
              <h2 style={{ marginTop: 16, fontSize: '1.3125rem', fontWeight: 800 }}>PDF 다운로드를 요청했습니다</h2>
              <p style={{ marginTop: 6, fontSize: 'var(--text-body)' }} className="muted">브라우저의 다운로드 목록에서 확인해 주세요.</p>
            </>
          )}
          {phase === 'fail' && (
            <>
              <span className="round-icon" style={{ background: 'rgb(244 33 46 / .1)', color: 'var(--danger)' }}>
                <CloseIcon size={28} />
              </span>
              <h2 style={{ marginTop: 16, fontSize: '1.3125rem', fontWeight: 800 }}>다운로드하지 못했습니다</h2>
              <p style={{ marginTop: 6, fontSize: 'var(--text-body)' }} className="muted">
                {subject.name} · {fmtDate(record.measuredAt)} 측정 결과지
              </p>
            </>
          )}
        </div>

        {phase === 'fail' ? (
          <div
            style={{ marginTop: 24, borderRadius: 'var(--r-md)', border: '2px solid rgb(244 33 46 / .25)', background: 'rgb(244 33 46 / .05)', padding: 16 }}
          >
            <p style={{ marginTop: 4, fontSize: 'var(--text-body)', fontWeight: 700, lineHeight: 1.4 }}>
              {guidance}
            </p>
          </div>
        ) : (
          <div className="card" style={{ marginTop: 24, borderRadius: 'var(--r-md)', padding: '14px 16px', display: 'flex', alignItems: 'center', gap: 12 }}>
            <span
              style={{
                width: 44, height: 44, borderRadius: 'var(--r-md)', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0,
                background: phase === 'done' ? 'rgb(23 191 99 / .15)' : 'var(--accent)',
                color: phase === 'done' ? 'var(--ok)' : 'var(--primary)',
              }}
            >
              <FileIcon size={22} />
            </span>
            <div style={{ minWidth: 0, flex: 1 }}>
              <p style={{ fontSize: 'var(--text-body)', fontWeight: 700, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{fileName}</p>
              <p style={{ marginTop: 2, fontSize: 'var(--text-caption)', color: 'var(--fg-60)', display: 'flex', alignItems: 'center', gap: 6 }}>
                파일 형식 <span className="pill pill-draft">PDF</span>
              </p>
            </div>
            {phase === 'done' && <CheckCircleIcon size={22} className="ok-icon" />}
          </div>
        )}

        {phase === 'preparing' && (
          <div className="bar indeterminate" style={{ marginTop: 20 }}>
            <div />
          </div>
        )}
        {phase === 'done' && fileUrl && <a className="btn btn-outline" href={fileUrl} download={fileName}>PDF 다시 다운로드</a>}
        {phase === 'done' && (
          <button className="btn btn-primary" style={{ marginTop: 24 }} onClick={onClose}>
            확인
          </button>
        )}
        {phase === 'fail' && (
          <div style={{ marginTop: 24, display: 'grid', gap: 12 }}>
            <button className="btn btn-primary" onClick={() => setAttempt((n) => n + 1)}>
              <RotateIcon /> 다시 시도
            </button>
            <button className="btn btn-outline" onClick={onClose}>
              닫기
            </button>
          </div>
        )}
      </section>
    </>
  );
}
