import { useEffect, useRef, useState } from 'react';
import { TopBar } from '../components/layout';
import { CheckIcon, PauseIcon, PlayIcon } from '../components/icons';
import { type Subject, type ResultRecord } from '../data';
import { sha256 } from '../data/device-capture';
import { type Choice, type ReviewSegment, suggestedSides } from '../data/review-sides';
import { teamApi } from '../data/teamApi';
import { ApiError } from '../../api/client';
import '../side-review.css';

type Event = {frame_index:number; source_time_ms:number};
type Segment = {segment_id:string; gait?:{method_id:string; events:Event[]}};
export function uncertainSegments(record: ResultRecord): ReviewSegment[] {
  return (record.live?.analysis?.segments ?? []).filter((s:Segment) =>
    s.gait?.method_id === 'bilateral-foot-separation/native-pts-1' && Array.isArray(s.gait.events) && s.gait.events.length > 0
  ).map((s:Segment) => ({id:s.segment_id, contacts:s.gait!.events.map(e => ({frame:e.frame_index, ms:e.source_time_ms}))}));
}

const names = {left:'왼발', right:'오른발', unknown:'모르겠음', issue:'누락·중복'};
const options = ['left','right','unknown','issue'] as const;

export function SideReviewPage({record, subject, segments, onSaved, onLater}: {
  record:ResultRecord; subject:Subject; segments:ReviewSegment[]; onSaved:()=>void; onLater:()=>void;
}) {
  const previous = record.live.side_review;
  const canMatchVideo = /^[0-9a-f]{64}$/.test(record.live.source_sha256);
  const [choices, setChoices] = useState<Choice[][]>(() => segments.map(s =>
    s.contacts.map((_c,i) => previous?.segments[s.id]?.contacts[i]?.choice ?? null)));
  const [file,setFile] = useState<File | null>(null);
  const [part,setPart] = useState(0);
  const [target,setTarget] = useState({i:0, play:false});
  const [shown,setShown] = useState(0);
  const [ready,setReady] = useState(false);
  const [playing,setPlaying] = useState(false);
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState('');
  const [conflict,setConflict] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const segment = segments[part]!;
  const contacts = segment.contacts;
  const labels = suggestedSides(choices[part]!);
  const total = segments.reduce((n,s) => n+s.contacts.length,0);
  const contact = contacts[shown]!;

  useEffect(() => {
    let cancelled = false;
    let input: import('mediabunny').Input | undefined;
    const el = canvas.current;
    setReady(false); setPlaying(false);
    if (!file || !el) return;
    async function display() {
      const {Input, MP4, BlobSource, CanvasSink} = await import('mediabunny');
      if (cancelled) return;
      input = new Input({formats:[MP4], source:new BlobSource(file!)});
      const track = await input.getPrimaryVideoTrack();
      if (!track || !await track.canDecode()) throw Error('이 기기에서 원본 영상을 열 수 없습니다.');
      if (cancelled) return;
      const sink = new CanvasSink(track,{width:Math.min(track.displayWidth,800),poolSize:1});
      function paint(image:import('mediabunny').WrappedCanvas) {
        if (el!.width !== image.canvas.width || el!.height !== image.canvas.height) {
          el!.width=image.canvas.width; el!.height=image.canvas.height;
        }
        const ctx = el!.getContext('2d');
        if (!ctx) throw Error('영상 프레임을 표시할 수 없습니다.');
        ctx.drawImage(image.canvas,0,0); setReady(true);
      }
      const t = contacts[target.i]!.ms/1000;
      if (!target.play) {
        const image = await sink.getCanvas(t + .000001);
        if (cancelled) return;
        if (!image || Math.abs(image.timestamp-t) > .000002) throw Error('착지 시각에 해당하는 원본 프레임을 찾지 못했습니다.');
        paint(image); return;
      }
      setPlaying(true);
      let wallStart: number | undefined, sourceStart = 0;
      for await (const image of sink.canvases(Math.max(0,t-.35),contacts.at(-1)!.ms/1000+.4)) {
        if (cancelled) return;
        if (wallStart === undefined) { wallStart=performance.now(); sourceStart=image.timestamp; }
        const wait = wallStart+(image.timestamp-sourceStart)*2000-performance.now();
        if (wait>0) await new Promise(resolve => setTimeout(resolve,wait));
        if (cancelled) return;
        paint(image);
        setShown(contacts.reduce((best,c,i) => Math.abs(c.ms-image.timestamp*1000) <
          Math.abs(contacts[best]!.ms-image.timestamp*1000) ? i : best,0));
      }
      if (!cancelled) setPlaying(false);
    }
    display().catch(e => {
      if (!cancelled) { setError(e instanceof Error ? e.message : '영상을 읽지 못했습니다.'); setReady(false); setPlaying(false); }
    }).finally(() => input?.dispose());
    return () => { cancelled=true; input?.dispose(); };
  }, [file, contacts, target]);

  function seek(i:number,play=false) {setError('');setReady(false);setShown(i);setTarget({i,play});}
  function move(p:number) { setPart(p); seek(0); window.scrollTo(0,0); }
  function mark(choice:Choice) {
    if (playing) seek(shown);
    setChoices(old => old.map((row,n) => n===part ? row.map((v,j) => j===shown ? choice : v) : row));
  }
  async function selectFile(chosen?:File) {
    if (!chosen) return;
    setBusy(true); setError('');
    try {
      if (await sha256(await chosen.arrayBuffer()) !== record.live.source_sha256) throw Error('분석한 영상과 다른 파일입니다. 원본 영상을 선택해 주세요.');
      setFile(chosen); seek(shown);
    } catch(e) {setError(e instanceof Error ? e.message : '원본 영상을 확인할 수 없습니다.');}
    finally {setBusy(false);}
  }
  async function save() {
    if (part < segments.length-1) {move(part+1);return;}
    setBusy(true);setError('');
    try {
      await teamApi.shared('/participants/'+subject.id+'/recordings/'+record.id+'/side-review',{
        method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({
          source_sha256:record.live.source_sha256,coords_sha256:record.live.coords_sha256,revision:previous?.revision ?? 0,
          segments:Object.fromEntries(segments.map((s,n)=>[s.id,s.contacts.map((c,i)=>({...c,choice:choices[n]![i]}))])),
        })});
      onSaved();
    } catch(e) {
      const stale = e instanceof ApiError && e.status===409;
      setConflict(stale); setError(stale ? '저장된 기록이 바뀌었습니다. 최신 기록을 다시 열어 주세요.' : '저장하지 못했습니다. 연결을 확인하고 다시 눌러 주세요.');
    } finally {setBusy(false);}
  }

  return <main className="screen has-cta-tall side-review">
    <TopBar title="착지 좌우 확인" subject={subject} nav="back" onNav={onLater}/>
    <section className="rs"><div className="rs-head"><h3>확인할 구간 {segments.length}개 · 착지 {total}개</h3>
      <p>{part+1} / {segments.length}구간 · {record.fileName}</p></div>
      {!canMatchVideo && <p>이 기록에는 원본 영상의 식별값이 없어 착지 장면을 확인할 수 없습니다.</p>}
      {!file && canMatchVideo && <>
        <button className="btn btn-outline" disabled={busy} onClick={() => fileInput.current?.click()}>{busy ? "원본 확인 중" : "분석에 사용한 원본 영상 선택"}</button>
        <input hidden ref={fileInput} type="file" accept="video/mp4,.mp4" disabled={busy} onChange={e=>{
          const f=e.target.files?.[0]; e.target.value=''; void selectFile(f);
        }}/></>}
      {file && <><div className="review-player live-review-player">
        <canvas ref={canvas} aria-label="현재 착지의 원본 영상"/>
        <span className="review-stamp">{ready ? `${playing ? '재생 중' : contact.frame+'프레임'} · ${labels[shown] ? names[labels[shown]!] : '좌우 미확인'}` : '영상 불러오는 중'}</span>
      </div><button className="btn btn-outline btn-sm" disabled={!ready || busy} onClick={()=>seek(shown,!playing)}>
        {playing ? <><PauseIcon size={18}/> 일시 정지</> : <><PlayIcon size={18}/> 이 착지부터 0.5배속 재생</>}</button></>}
      <div className="mcard"><h3 className="mcard-title">{shown+1}번째 착지 · {(contact.ms/1000).toFixed(2)}초</h3>
        <p className="mcard-sub">대상자 기준으로 첫발을 고르면 번갈아 제안합니다. 틀린 표시만 고쳐 주세요.</p>
        <div className="review-options">{options.map(opt=><button key={opt} className={'btn btn-sm btn-outline opt-'+opt}
          disabled={!ready || busy} aria-pressed={labels[shown]===opt} onClick={()=>mark(opt)}>{names[opt]}</button>)}</div>
        {labels[shown]==='issue' && <p className="mcard-foot">앞뒤 간격을 제외합니다. 다음 착지에서 다시 시작할 발을 골라 주세요.</p>}</div>
      <h3>착지 목록</h3><div className="review-list">{contacts.map((c,i)=><button key={c.frame}
        disabled={!file || busy} aria-current={shown===i?'step':undefined} onClick={()=>{seek(i);canvas.current?.scrollIntoView({block:'center'});}}>
        <span>{i+1}</span><b className={'tag-'+labels[i]}>{labels[i] ? names[labels[i]!] : '미확인'}</b>{labels[i] && !choices[part]![i] && <small>제안</small>}</button>)}</div>
      {part>0 && <button className="btn btn-outline" disabled={busy} onClick={()=>move(part-1)}>이전 구간</button>}
    </section>
    <footer className="bottom-cta"><div className="stack">{error && <p role="alert">{error}</p>}
      {conflict ? <button className="btn btn-primary" onClick={onSaved}>최신 기록 열기</button> :
        <button className="btn btn-primary" disabled={!ready || busy || labels.includes(null)} onClick={save}>
          <CheckIcon size={18}/>{part+1<segments.length?'확인하고 다음 구간':busy?'저장 중':'확인하고 결과지 보기'}</button>}
      <button className="btn btn-outline btn-sm" disabled={busy} onClick={onLater}>나중에 확인</button></div></footer>
  </main>;
}
