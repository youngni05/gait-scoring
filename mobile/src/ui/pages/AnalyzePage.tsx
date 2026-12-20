import { CaptureDateField } from '../components/CaptureDateField';
/**
 * 06 영상 선택 · 06-1 영상 미리보기 · 06-2 분석 진행 중 · 06-3 분석 실패.
 * 한 주소 안에서 단계(phase)만 바꾼다. 분석 중에 뒤로 가기로 빠져나가 결과를 잃는 일을 줄이기 위해서다.
 *
 * 브라우저가 프레임별 좌표를 추출하고 팀 서버가 접수한 촬영의 결과 화면을 연다.
 */
import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { PageError, PageLoading, Steps, TopBar, type StepState } from '../components/layout';
import {
  CheckCircleIcon,
  CheckIcon,
  CircleIcon,
  FileIcon,
  FilmIcon,
  FolderOpenIcon,
  InfoIcon,
  PauseIcon,
  PlayIcon,
  RefreshIcon,
  RotateIcon,
  TriangleAlertIcon,
} from '../components/icons';
import { LoadingMark } from '../components/brand';
import { AnalysisFailedError, isDemo, dataSource, displayDay, fmtDate, type ResultRecord } from '../data';
import { readCaptureTime } from '../../pose/browser-video-source';
import { poseModels, type PoseModel } from '../../pose/mediapipe-model';
import { useLeaveGuard, useNavigate, useParams } from '../router';
import { useAsync } from '../session';
import { NotFound } from './NotFound';

type Phase = 'pick' | 'preview' | 'running' | 'server' | 'failed' | 'done' | 'open-report';

interface Picked {
  /** 실제로 고른 파일. 예시 영상이면 null */
  file: File | null;
  name: string;
  /** 실제 영상이면 재생용 주소, 예시 영상이면 null */
  url: string | null;
  durationSec: number | null;
  fileDate: Date;
  metadataTime: string | null | undefined; // undefined while reading
}

const STAGES = ['영상 확인', '보행 구간 찾기', '관절 움직임 분석', '결과지 만들기'];
/** 남은 시간 안내용 대략적인 전체 분석 시간(초). 실제 연결 시 측정값으로 바꾼다. */
const EXPECTED_SEC = 6;

const fmtClock = (sec: number) => `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, '0')}`;
const fmtLength = (sec: number | null) => (sec === null ? '확인 중' : `${Math.floor(sec / 60)}분 ${Math.round(sec % 60)}초`);

export function AnalyzePage() {
  const { subjectId = '' } = useParams();
  return <AnalyzeContent key={subjectId} subjectId={subjectId} />;
}

function AnalyzeContent({subjectId}: {subjectId: string}) {
  const navigate = useNavigate();
  const loaded = useAsync((signal) => dataSource.getSubject(subjectId, signal), [subjectId]);
  const subject = loaded.data;
  const recovery = useAsync(() => dataSource.pendingCapture(subjectId), [subjectId]);

  const [cleaning, setCleaning] = useState(false);
  const [cleanupError, setCleanupError] = useState<string | null>(null);
  const cleanupAbort = useRef<AbortController | null>(null);
  useEffect(() => () => cleanupAbort.current?.abort(), []);

  const [editedDay, setEditedDay] = useState<string | null>(null);
  const [editedHeight, setEditedHeight] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>('pick');
  const [serverPose, setServerPose] = useState(false);
  const [poseModel, setPoseModel] = useState<PoseModel>('full');
  const [picked, setPicked] = useState<Picked | null>(null);
  const [progressText,setProgressText]=useState('');
  const [pct, setPct] = useState(0);
  const [assetPercent,setAssetPercent] = useState<number>();
  useLeaveGuard(cleaning || phase === 'running' || phase === 'preview' || phase === 'failed', '분석 또는 저장 확인이 끝나지 않았습니다. 화면을 나갈까요?');
  const [resultId, setResultId] = useState<string | null>(null);
  const [failure, setFailure] = useState<{ code: string; reason: string } | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const metadataDay = picked?.metadataTime?.slice(0, 10);
  const fileDay = picked?.file ? displayDay(picked.fileDate.toISOString()) : '';
  const day = editedDay ?? (metadataDay || fileDay);
  const daySource = !day ? 'unknown'
    : day === metadataDay ? 'metadata'
    : editedDay !== null ? 'user_entered'
    : 'file_modified';
  const registeredHeight = subject?.heightCm;
  const usableHeight = registeredHeight != null && registeredHeight >= 100 && registeredHeight <= 220;
  const height = editedHeight ?? (usableHeight ? String(registeredHeight) : '');
  const today = new Intl.DateTimeFormat('sv-SE', {timeZone:'Asia/Seoul'}).format(new Date());
  const invalidDay = Boolean(day && (day > today || (subject?.birth && day < subject.birth)));
  const invalidHeight = Boolean(height && (!Number.isInteger(Number(height) * 10) || Number(height) < 100 || Number(height) > 220));

  // 선택한 영상의 임시 주소는 화면을 떠나거나 영상을 바꿀 때 해제한다.
  const pickedUrl = picked?.url ?? null;
  useEffect(() => () => { if (pickedUrl) URL.revokeObjectURL(pickedUrl); }, [pickedUrl]);

  function showRecord(record: ResultRecord) {
    setResultId(record.id);
    if (record.serverState === 'pending') {
      setPct(95);
      setProgressText('서버에서 보행을 분석하고 있습니다.');
      setPhase('server');
    } else if (record.serverState === 'failed') {
      setPhase('open-report');
    } else {
      setPct(100);
      setProgressText('분석이 완료되었습니다.');
      setPhase('done');
    }
  }

  // 분석 진행. 화면을 떠나면 진행 중인 분석을 취소한다.
  useEffect(() => {
    if (phase !== 'running') return;
    const abort = new AbortController();
    dataSource
      .analyzeVideo(subjectId, picked?.file ?? null, (p,detail,asset) => {if(!abort.signal.aborted){setPct(p);setAssetPercent(asset);setProgressText(detail??'');}}, abort.signal, {day,daySource,metadataTime:picked?.metadataTime ?? null,mode:'guided',height:height ? Number(height) : null,serverPose,poseModel})
      .then((rec) => {
        if (abort.signal.aborted) return;
        showRecord(rec);
      })
      .catch((e) => {
        if (abort.signal.aborted) return;
        setFailure(
          e instanceof AnalysisFailedError
            ? { code: e.code, reason: e.reason }
            : { code: 'GA-000', reason: e instanceof Error ? e.message : '분석하지 못했습니다' },
        );
        setPhase('failed');
        recovery.reload();
      });
    return () => abort.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase]);

  useEffect(() => {
    if (phase !== 'server' || !resultId) return;
    const abort = new AbortController();
    let timer: number;
    const poll = async () => {
      try {
        const record = await dataSource.getResult(subjectId, resultId, abort.signal);
        if (abort.signal.aborted) return;
        if (!record) return setPhase('open-report');
        showRecord(record);
        if (record.serverState !== 'pending') return;
        timer = window.setTimeout(poll, 3000);
      } catch {
        if (abort.signal.aborted) return;
        setProgressText('연결 상태를 확인하고 있습니다. 잠시 후 다시 확인합니다.');
        timer = window.setTimeout(poll, 10000);
      }
    };
    timer = window.setTimeout(poll, 3000);
    return () => { abort.abort(); clearTimeout(timer); };
  }, [phase, resultId, subjectId]);

  useEffect(() => {
    if (isDemo || !resultId || (phase !== 'done' && phase !== 'open-report')) return;
    const timer = window.setTimeout(() => navigate(`/subjects/${subjectId}/results/${resultId}`, { replace: true }), phase === 'done' ? 500 : 0);
    return () => clearTimeout(timer);
  }, [phase, resultId, subjectId, navigate]);

  const discardRejected = async () => {
    const pending = recovery.data;
    if (!pending?.canDiscard || cleanupAbort.current || phase === 'running') return;
    if (!window.confirm('영상을 다시 선택할까요? 원본 영상과 이전 결과는 그대로 남아 있습니다.')) return;
    const abort = new AbortController();
    cleanupAbort.current = abort;
    setCleaning(true);
    setCleanupError(null);
    try {
      const saved = await dataSource.discardRejectedCapture(subjectId, pending.id, abort.signal);
      if (abort.signal.aborted) return;
      if (saved) { showRecord(saved); }
      else {
        setPicked(null); setFailure(null); setEditedDay(null); setEditedHeight(null); setPhase('pick');
        recovery.reload();
      }
    } catch {
      if (!abort.signal.aborted) setCleanupError('저장 여부를 확인하지 못해 요청을 보관했습니다. 연결 상태와 로그인 상태를 확인한 뒤 다시 시도해 주세요.');
    } finally {
      if (!abort.signal.aborted) { cleanupAbort.current = null; setCleaning(false); }
    }
  };

  const backToDetail = () => navigate(`/subjects/${subjectId}`);
  if (loaded.loading) return <PageLoading title="새 보행 영상 분석" nav="back" onNav={backToDetail} />;
  if (loaded.error) return <PageError title="새 보행 영상 분석" onNav={backToDetail} onRetry={loaded.reload} />;
  if (!subject) return <NotFound />;
  if (recovery.loading) return <PageLoading title="저장 요청 확인" nav="back" onNav={backToDetail} />;
  if (recovery.error) return <PageError title="저장 요청 확인" onNav={backToDetail} onRetry={recovery.reload} />;

  const openPicker = () => fileInput.current?.click();

  const onFile = (file: File | undefined) => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setServerPose(false);
    setPoseModel('full');
    setEditedDay(null);
    setEditedHeight(null);
    setPicked({ file, name: file.name, url, durationSec: null, fileDate: new Date(file.lastModified), metadataTime: undefined });
    setPhase('preview');
    void readCaptureTime(file).catch(() => null).then(metadataTime => {
      setPicked(current => current?.url === url ? { ...current, metadataTime } : current);
    });
  };

  const useSample = () => {
    setEditedDay(null);
    setPicked({ file: null, name: 'walk_sample.mp4', url: null, durationSec: 24, fileDate: new Date(), metadataTime: null });
    setPhase('preview');
  };

  const start = () => {
    setPct(0);setAssetPercent(undefined);setProgressText('');
    setFailure(null);
    setPhase('running');
  };

  const showingProgress = phase === 'running' || phase === 'server' || (!isDemo && phase === 'done');
  const stepStates: [StepState, StepState, StepState] =
    phase === 'pick' || phase === 'preview'
      ? ['now', 'todo', 'todo']
      : phase === 'running' || phase === 'server'
        ? ['done', 'now', 'todo']
        : phase === 'failed'
          ? ['done', 'fail', 'todo']
          : ['done', 'done', 'now'];

  const title = phase === 'pick' || phase === 'preview' ? '새 보행 영상 분석' : '보행 영상 분석';
  // 분석 중에는 뒤로 가기를 숨긴다(디자인 06-2).
  const nav = showingProgress ? undefined : 'back';
  const onBack = () => {
    if (phase === 'preview') return setPhase('pick');
    backToDetail();
  };

  const stageIndex = isDemo ? Math.min(3, Math.floor(pct / 25)) : pct === 0 ? 0 : pct < 90 ? 1 : pct < 95 ? 2 : pct < 100 ? 3 : 4;
  const remainSec = Math.max(0, Math.round(((100 - pct) / 100) * EXPECTED_SEC));

  return (
    <div className={`screen ${phase === 'failed' ? 'has-cta-tall' : 'has-cta'}`} style={phase === 'pick' ? { paddingBottom: 160 } : undefined}>
      <TopBar title={title} nav={nav} onNav={onBack} subject={subject} />
      <Steps states={stepStates} />

      <input
        ref={fileInput}
        type="file"
        accept="video/*"
        hidden
        onChange={(e) => {
          onFile(e.target.files?.[0]);
          e.target.value = '';
        }}
      />

      {recovery.data && (phase === 'pick' || phase === 'failed') && <section className="card capture-recovery" aria-labelledby="recovery-title">
        <h2 id="recovery-title">이전 영상의 저장 여부를 확인해 주세요</h2>
        <p className="capture-recovery-file"><FileIcon size={18} /><span>{recovery.data.fileName}</span></p>
        <p>영상을 다시 선택할 필요 없이 저장 여부를 확인할 수 있습니다.</p>
        <button className="btn btn-primary btn-sm" disabled={cleaning} onClick={start}>이전 저장 요청 이어가기</button>
        {recovery.data.rejectionStatus && <p>서버가 요청을 거절했습니다 (응답 코드 {recovery.data.rejectionStatus}). {recovery.data.canDiscard ? '영상을 다시 선택해 분석해 주세요. 같은 문제가 반복되면 담당자에게 알려 주세요.' : '이전 저장 여부가 불확실해 요청을 보관합니다. 담당자에게 확인해 주세요.'}</p>}
        {recovery.data.canDiscard && <button className="btn btn-outline btn-sm" disabled={cleaning} onClick={() => void discardRejected()}>
          {cleaning ? '서버 저장 여부 확인 중…' : '다시 분석하기'}
        </button>}
        {cleanupError && <p role="alert">{cleanupError}</p>}
      </section>}
      {/* 06 영상 선택 */}
      {phase === 'pick' && !recovery.data && (
        <section style={{ margin: '24px 20px 0' }}>
          <h2 style={{ fontSize: '1.25rem', fontWeight: 800 }}>분석할 보행 영상을 선택해 주세요</h2>
          <p style={{ marginTop: 6, fontSize: 'var(--text-body)' }} className="muted">전신이 보이게 한 방향으로 5~6초 이상 걷는 영상을 선택해 주세요. GDI는 정면·비스듬한 방향·측면에서 분석할 수 있습니다. 멈추거나 돌아서는 장면은 피해 주세요.</p>
          <button className="pick-area" onClick={openPicker}>
            <span style={{ width: 80, height: 80, borderRadius: 999, background: '#fff', color: 'var(--primary)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <FilmIcon size={34} />
            </span>
            <span style={{ marginTop: 20, fontSize: 'var(--text-heading)', fontWeight: 800 }}>휴대폰에서 영상 선택</span>
            <span style={{ marginTop: 6, fontSize: 'var(--text-body)' }} className="muted">갤러리 또는 파일에서 불러옵니다</span>
            <span
              style={{ marginTop: 24, height: 48, padding: '0 24px', borderRadius: 'var(--r-lg)', background: 'var(--primary)', color: '#fff', fontSize: 'var(--text-body)', fontWeight: 700, display: 'inline-flex', alignItems: 'center', gap: 8 }}
            >
              <FolderOpenIcon size={18} /> 영상 선택
            </span>
          </button>
          {isDemo && <button className="demo-link" onClick={useSample}>
            <span className="pill pill-draft">데모</span> 휴대폰 영상 없이 예시 영상으로 진행
          </button>}
        </section>
      )}

      {/* 06-1 영상 미리보기 */}
      {phase === 'preview' && picked && (
        <section style={{ margin: '20px 20px 0' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
            <h2 style={{ fontSize: '1.125rem', fontWeight: 800 }}>선택한 영상</h2>
            <span style={{ fontSize: 'var(--text-caption)', fontWeight: 700, color: 'var(--ok)', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              <CheckCircleIcon size={16} /> 선택 완료
            </span>
          </div>
          <div className="capture-fields" key={picked.url}>
            {!isDemo && <div className="field">
              <label htmlFor="analysis-location">관절 분석 위치</label>
              <select className="input" id="analysis-location" value={serverPose ? 'server' : 'phone'}
                onChange={e => setServerPose(e.target.value === 'server')}>
                <option value="phone">휴대폰에서 분석</option>
                <option value="server" disabled={location.protocol !== 'https:'}>서버에서 분석 (HTTPS)</option>
              </select>
              <p className="muted">{serverPose ? 'MP4·MOV(64 MiB 이하)를 팀 서버에 전송합니다. 관절 추출 완료·실패·취소 시 서버의 영상 사본을 삭제합니다.' : '원본 영상은 이 기기에 두고 분석 데이터만 전송합니다.'}</p>
            </div>}
            {!isDemo && <div className="field">
              <label htmlFor="analysis-model">관절 분석 모델</label>
              <select className="input" id="analysis-model" value={poseModel}
                onChange={e => setPoseModel(e.target.value === 'heavy' ? 'heavy' : 'full')}
                aria-describedby={poseModel === 'heavy' ? 'heavy-model-note' : undefined}>
                <option value="full">{poseModels.full.label} (기본)</option>
                <option value="heavy">{poseModels.heavy.label}</option>
              </select>
              {poseModel === 'heavy' && <p className="muted" id="heavy-model-note">{serverPose ? '분석에 시간이 더 걸릴 수 있습니다.' : '모델 파일이 더 크고 분석에 시간이 더 걸릴 수 있습니다.'}</p>}
            </div>}
            <CaptureDateField value={day} min={subject.birth} onChange={setEditedDay} />
            {picked.metadataTime === undefined && <p role="status">영상의 촬영일을 확인하고 있습니다.</p>}
            {invalidDay && <p className="field-error" role="alert">생년월일부터 오늘까지의 날짜를 선택해 주세요.</p>}
            <div className="field">
              <label htmlFor="capture-height">촬영 당시 키</label>
              <div className="input-wrap">
                <input id="capture-height" className={'input pad-right' + (invalidHeight ? ' invalid' : '')}
                  type="number" inputMode="decimal" min={100} max={220} step="0.1" placeholder="키 입력"
                  value={height} aria-invalid={invalidHeight} aria-describedby={invalidHeight ? 'height-error' : undefined}
                  onChange={e => setEditedHeight(e.target.value)} />
                <span className="input-suffix">cm</span>
              </div>
              {invalidHeight && <p className="field-error" id="height-error">100~220 cm 사이에서 소수 첫째 자리까지 입력해 주세요.</p>}
            </div>
          </div>
          <VideoPreview picked={picked} onDuration={(d) => setPicked((p) => (p ? { ...p, durationSec: d } : p))} />
          <dl className="card" style={{ marginTop: 16, borderRadius: 'var(--r-md)', padding: '14px 16px', display: 'grid', gridTemplateColumns: 'auto 1fr', rowGap: 8, fontSize: 'var(--text-body)' }}>
            <dt className="muted">파일명</dt>
            <dd style={{ fontWeight: 600, textAlign: 'right', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{picked.name}</dd>
            <dt className="muted">영상 길이</dt>
            <dd style={{ fontWeight: 600, textAlign: 'right' }}>{fmtLength(picked.durationSec)}</dd>
            <dt className="muted">파일 날짜</dt>
            <dd style={{ fontWeight: 600, textAlign: 'right' }}>{fmtDate(picked.fileDate.toISOString())}</dd>
          </dl>
          <button className="btn btn-outline btn-sm" style={{ marginTop: 12 }} onClick={openPicker}>
            <RefreshIcon size={18} /> 다른 영상 선택
          </button>
        </section>
      )}

      {/* 06-2 분석 진행 중 · 완료 */}
      {(showingProgress || phase === 'done') && picked && <FileCard picked={picked} modelLabel={isDemo || recovery.data ? undefined : poseModels[poseModel].label} />}
      {showingProgress && (
        <section style={{ margin: '24px 20px 0' }} role="status" aria-live="polite">
          <p style={{ fontSize: 'var(--text-body)', fontWeight: 600, display: 'flex', alignItems: 'center', gap: 6 }} className="primary">
            {phase === 'done' ? <><CheckCircleIcon size={22} /> 분석 완료</> : <><LoadingMark size={22} /> {assetPercent === undefined ? '분석하고 있습니다' : '분석 파일 다운로드'}</>}
          </p>
          <p style={{ marginTop: 4, fontSize: '3rem', fontWeight: 800, lineHeight: 1, letterSpacing: '-0.02em' }}>
            {assetPercent ?? pct}
            <span style={{ fontSize: '1.625rem' }}>%</span>
          </p>
          <div className="bar" style={{ marginTop: 16, height: 12 }}>
            <div style={{ width: `${assetPercent ?? pct}%` }} />
          </div>

          <p style={{ marginTop: 8, fontSize: 'var(--text-caption)' }} className="muted">{isDemo ? '예상 남은 시간 약 '+remainSec+'초' : progressText || (pct >= 90 ? '추출한 좌표를 확인하고 있습니다.' : '영상 프레임에서 관절 위치 추출 중')}</p>
          <ol style={{ marginTop: 24, borderRadius: 'var(--r-lg)', border: '1px solid var(--border)' }}>
            {(isDemo ? STAGES : ["영상 확인","프레임별 관절 위치 추출","좌표 추출 검산","서버에서 분석 진행"]).map((name, i) => {
              const state = i < stageIndex ? 'done' : i === stageIndex ? 'now' : 'wait';
              return (
                <li
                  key={name}
                  style={{
                    padding: '14px 16px', display: 'flex', alignItems: 'center', gap: 12,
                    borderTop: i === 0 ? undefined : '1px solid var(--border)',
                    background: state === 'now' ? 'rgb(227 236 246 / .6)' : undefined,
                    borderRadius: i === 0 ? 'var(--r-lg) var(--r-lg) 0 0' : i === 3 ? '0 0 var(--r-lg) var(--r-lg)' : undefined,
                  }}
                >
                  {state === 'done' && <CheckCircleIcon size={22} className="ok-icon" />}
                  {state === 'now' && <LoadingMark size={24} />}
                  {state === 'wait' && <CircleIcon size={22} className="faint" />}
                  <span style={{ fontSize: 'var(--text-body)', fontWeight: state === 'now' ? 700 : 400, color: state === 'done' ? 'var(--fg-70)' : state === 'wait' ? 'var(--fg-50)' : undefined }}>
                    {name}
                  </span>
                  {state === 'now' && <span style={{ marginLeft: 'auto', fontSize: 'var(--text-caption)', fontWeight: 700 }} className="primary">진행 중</span>}
                  {state === 'wait' && <span style={{ marginLeft: 'auto', fontSize: 'var(--text-caption)', fontWeight: 600, color: 'var(--fg-40)' }}>대기</span>}
                </li>
              );
            })}
          </ol>
        </section>
      )}
      {isDemo && phase === 'done' && (
        <section style={{ margin: '40px 20px 0', display: 'flex', flexDirection: 'column', alignItems: 'center', textAlign: 'center' }} role="status">
          <span style={{ width: 96, height: 96, borderRadius: 999, background: 'rgb(23 191 99 / .15)', color: 'var(--ok)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
            <CheckIcon size={40} />
          </span>
          <h2 style={{ marginTop: 24, fontSize: '1.5rem', fontWeight: 800 }}>분석이 완료되었습니다</h2>
          <p style={{ marginTop: 8, fontSize: 'var(--text-body)', lineHeight: 1.6 }} className="muted">
            {subject.name} 님의 측정 결과지가
            <br />
            준비되었습니다.
          </p>
        </section>
      )}

      {/* 06-3 분석 실패 */}
      {phase === 'failed' && (
        <>
          <section role="alert" style={{ padding: '32px 20px 0', display: 'flex', flexDirection: 'column', alignItems: 'center', textAlign: 'center' }}>
            <span style={{ width: 80, height: 80, borderRadius: 999, background: 'rgb(244 33 46 / .1)', color: 'var(--danger)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <TriangleAlertIcon size={34} />
            </span>
            <h2 style={{ marginTop: 20, fontSize: '1.4375rem', fontWeight: 800 }}>영상을 분석하지 못했습니다</h2>
            <p style={{ marginTop: 8, fontSize: 'var(--text-body)' }} className="muted">아래 원인을 확인한 뒤 다시 시도해 주세요.</p>
          </section>
          <section style={{ margin: '24px 20px 0', borderRadius: 'var(--r-lg)', border: '2px solid rgb(244 33 46 / .3)', background: 'rgb(244 33 46 / .05)', padding: 20 }}>
            <p style={{ fontSize: 'var(--text-caption)', fontWeight: 700, color: 'var(--danger)' }}>원인</p>
            <p style={{ marginTop: 4, fontSize: '1.125rem', fontWeight: 800, lineHeight: 1.4 }}>{failure?.reason ?? '영상을 분석하지 못했습니다'}</p>
            <ul style={{ marginTop: 16, display: 'grid', gap: 10, fontSize: 'var(--text-body)', lineHeight: 1.6 }}>
              {['대상자의 머리부터 발끝까지 화면에 보이는지', '여러 걸음을 이어서 걷는 장면이 포함되어 있는지', '화면이 심하게 흔들리거나 어둡지 않은지'].map((t) => (
                <li key={t} style={{ display: 'flex', gap: 10 }}>
                  <CheckIcon size={16} className="primary check-mt" /> {t}
                </li>
              ))}
            </ul>
          </section>
          {picked && <FileCard picked={picked} errorCode={failure?.code ?? 'GA-000'} dim modelLabel={isDemo || recovery.data ? undefined : poseModels[poseModel].label} />}
        </>
      )}

      {/* 하단 고정 영역 */}
      <div className="bottom-cta" style={phase === 'pick' ? { paddingTop: 12 } : undefined}>
        {phase === 'pick' && !recovery.data && (
          <>
            <p className="hint">영상을 선택하면 분석을 시작할 수 있습니다</p>
            <button className="btn btn-primary" disabled>
              <PlayIcon size={16} /> 분석 시작
            </button>
          </>
        )}
        {phase === 'preview' && (
          <button className="btn btn-primary" disabled={invalidHeight || invalidDay || picked?.metadataTime === undefined} onClick={start}>
            <PlayIcon size={16} /> 분석 시작
          </button>
        )}
        {phase === 'running' && (
          <div className="stack"><p style={{ display: 'flex', alignItems: 'center', gap: 12, fontSize: 'var(--text-body)', color: 'var(--fg-80)', padding: '4px 0' }}>
            <InfoIcon size={20} className="primary" /> 분석이 끝날 때까지 앱을 닫지 말아 주세요.
          </p>{!isDemo && <button className="btn btn-outline" onClick={() => {
            setPhase(recovery.data || !picked ? 'pick' : 'preview');
          }}>분석 취소</button>}</div>
        )}
        {phase === 'server' && <button className="btn btn-outline" onClick={() => navigate(`/subjects/${subjectId}/results`)}>이전 결과 목록으로</button>}
        {isDemo && phase === 'done' && (
          <button className="btn btn-primary" onClick={() => navigate(`/subjects/${subject.id}/results/${resultId}`, { replace: true })}>
            <FileIcon /> 결과지 보기
          </button>
        )}
        {phase === 'failed' && (
          <div className="stack">
            <button className="btn btn-primary" disabled={invalidHeight || invalidDay || cleaning} onClick={start}>
              <RotateIcon /> 다시 시도
            </button>
            <button className="btn btn-outline" disabled={Boolean(recovery.data) || cleaning} onClick={openPicker}>
              <FolderOpenIcon /> 다른 영상 선택
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

function FileCard({ picked, errorCode, dim, modelLabel }: { picked: Picked; errorCode?: string | undefined; dim?: boolean | undefined; modelLabel?: string | undefined }) {
  return (
    <section className="card" style={{ margin: errorCode ? '16px 20px 0' : '20px 20px 0', padding: 12, display: 'flex', alignItems: 'center', gap: 12 }}>
      <Thumb picked={picked} size={56} dim={dim} />
      <div style={{ minWidth: 0, flex: 1 }}>
        <p style={{ fontSize: 'var(--text-body)', fontWeight: 700, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{picked.name}</p>
        <p style={{ fontSize: 'var(--text-caption)' }} className="muted">
          {fmtLength(picked.durationSec)} · {errorCode ? `오류 코드 ${errorCode}` : `파일 날짜 ${fmtDate(picked.fileDate.toISOString())}`}
        </p>
        {modelLabel && <p style={{ fontSize: 'var(--text-caption)' }} className="muted">{modelLabel}</p>}
      </div>
    </section>
  );
}

/** 작은 미리보기. 실제 영상이면 첫 장면을, 예시 영상이면 그림을 보여준다. */
function Thumb({ picked, size, dim }: { picked: Picked; size: number; dim?: boolean | undefined }) {
  const style = { width: size, height: size, borderRadius: 'var(--r-md)', objectFit: 'cover' as const, flexShrink: 0, opacity: dim ? 0.7 : 1, background: 'var(--secondary)' };
  if (picked.url) return <video src={`${picked.url}#t=0.5`} muted playsInline preload="metadata" style={style} />;
  return <SampleArt style={style} />;
}

/** 예시 영상 자리에 쓰는 간단한 그림(복도를 걷는 사람). */
function SampleArt({ style }: { style: CSSProperties }) {
  return (
    <svg viewBox="0 0 300 400" preserveAspectRatio="xMidYMid slice" style={style} aria-hidden="true">
      <rect width="300" height="400" fill="#33424c" />
      <path d="M0 400 L110 170 L190 170 L300 400Z" fill="#4a5b66" />
      <path d="M110 170 L110 0 M190 170 L190 0" stroke="#5b6d78" strokeWidth="2" />
      <g fill="none" stroke="#e3ecf6" strokeWidth="9" strokeLinecap="round" strokeLinejoin="round">
        <circle cx="150" cy="150" r="16" fill="#e3ecf6" stroke="none" />
        <path d="M150 170 L148 250 M148 190 L126 230 M148 190 L172 226 M148 250 L128 320 L118 340 M148 250 L170 312 L186 334" />
      </g>
    </svg>
  );
}

/** 06-1의 큰 미리보기. 재생 버튼과 진행 막대는 디자인에 맞춰 직접 그린다. */
function VideoPreview({ picked, onDuration }: { picked: Picked; onDuration: (sec: number) => void }) {
  const ref = useRef<HTMLVideoElement>(null);
  const [playing, setPlaying] = useState(false);
  const [cur, setCur] = useState(0);
  const total = picked.durationSec ?? 0;

  const toggle = () => {
    const v = ref.current;
    if (!v) return;
    if (v.paused) void v.play();
    else v.pause();
  };

  return (
    <div style={{ position: 'relative', width: '100%', aspectRatio: '3 / 4', borderRadius: 'var(--r-lg)', overflow: 'hidden', background: 'var(--secondary)' }}>
      {picked.url ? (
        <video
          ref={ref}
          src={picked.url}
          playsInline
          preload="metadata"
          style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
          onLoadedMetadata={(e) => onDuration(e.currentTarget.duration)}
          onTimeUpdate={(e) => setCur(e.currentTarget.currentTime)}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onEnded={() => setPlaying(false)}
        />
      ) : (
        <SampleArt style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }} />
      )}
      {picked.url && (
        <button
          aria-label={playing ? '일시 정지' : '재생'}
          onClick={toggle}
          style={{
            position: 'absolute', inset: 0, margin: 'auto', width: 80, height: 80, borderRadius: 999,
            background: 'rgb(15 20 25 / .6)', backdropFilter: 'blur(6px)', color: '#fff',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            opacity: playing ? 0 : 1, transition: 'opacity .2s',
          }}
        >
          {playing ? <PauseIcon size={30} /> : <PlayIcon size={30} />}
        </button>
      )}
      <div style={{ position: 'absolute', bottom: 0, left: 0, right: 0, padding: 16, background: 'linear-gradient(to top, rgb(15 20 25 / .8), transparent)' }}>
        <div style={{ height: 6, borderRadius: 999, background: 'rgb(255 255 255 / .3)' }}>
          <div style={{ height: 6, borderRadius: 999, background: 'var(--primary)', width: total ? `${(cur / total) * 100}%` : 0 }} />
        </div>
        <div style={{ marginTop: 8, display: 'flex', justifyContent: 'space-between', color: '#fff', fontSize: 'var(--text-caption)', fontWeight: 600 }}>
          <span>{fmtClock(cur)}</span>
          <span>{total ? fmtClock(total) : '--:--'}</span>
        </div>
      </div>
    </div>
  );
}
