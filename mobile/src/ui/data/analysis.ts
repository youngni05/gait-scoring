import { BrowserVideoSource } from '../../pose/browser-video-source';
import { MediaPipePoseExtractor, PoseInferenceError } from '../../pose/mediapipe-extractor';
import type { PoseModel } from '../../pose/mediapipe-model';
import { extractVideo } from '../../pose/extract-video';
import type { AnalysisProgress, CaptureDaySource } from './source';

import { teamApi } from './teamApi';
import { preparePoseAssets } from './pose-assets';
import { extractOnServer } from '../../api/server-video-pose';

export function postJson(path: string, body: unknown, signal: AbortSignal) {
  return teamApi.shared<any>(path, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) }, signal);
}

async function sha256(bytes: ArrayBuffer) {
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
}

async function extractOnDevice(file: File, signal: AbortSignal, progress: AnalysisProgress, variant: PoseModel) {
  progress(0,'영상 형식과 길이를 확인하고 있습니다.');
  const session = await new BrowserVideoSource(document.createElement('div')).open(file, signal);
  let assets: Awaited<ReturnType<typeof preparePoseAssets>> | undefined;
  try {
    progress(0,'저장된 관절 모델과 실행 파일을 확인하고 있습니다.');
    const prepared = await preparePoseAssets(teamApi.base,signal,(text,percent)=>progress(0,text,percent),variant);
    assets = prepared;
    const modelHash = prepared.modelHash;
    progress(0,'분석 파일을 확인했습니다. 관절 분석기를 시작합니다.');
    const sourceHash = await sha256(await file.arrayBuffer());
    async function extractWith(delegate: 'GPU' | 'CPU') {
      let engine: MediaPipePoseExtractor;
      try { engine = await MediaPipePoseExtractor.create(signal, 1, 'ImageData', prepared.modelBytes, delegate, prepared.files, variant); }
      catch (cause) { signal.throwIfAborted(); throw new PoseInferenceError('관절 추출기를 시작하지 못했습니다.', { cause }); }
      try {
        const run = await extractVideo(session, engine, signal, count => {
          if (count > 2000) throw new Error('이 로컬 분석은 2,000프레임 이하 영상을 지원합니다.');
          progress(Math.round(5 + 80 * count / (session.verification?.expected.length || count)), delegate + '로 관절 추출 중 · '+count+'프레임');
        });
        return { run, configuration: engine.configuration, inputObject: engine.inputObject };
      } finally { await engine.dispose(); }
    }
    const {run, configuration, inputObject} = await extractWith('GPU').catch(error => {
      signal.throwIfAborted();
      if (!(error instanceof PoseInferenceError)) throw error;
      progress(3,'GPU 실행이 어려워 CPU로 처음부터 분석합니다.');
      return extractWith('CPU');
    });
    if (!session.verification?.complete || run.frames.length !== session.verification.expected.length) throw new Error('전체 프레임 시각을 확인하지 못했습니다.');
    const { width, height, orientation, rotationAppliedDegrees } = session.info;
    return {width,height,orientation,rotationAppliedDegrees,frames:run.frames,configuration,inputObject,sourceHash,modelHash,
      profile:`team-browser-${variant}-${configuration.delegate.toLowerCase()}-video/1`};
  } finally {
    assets?.dispose();
    await session.dispose();
  }
}

export async function extractCapture(file: File, aliasId: string, day: string, mode: 'guided'|'fixed', signal: AbortSignal, progress: AnalysisProgress, captureHeight:number|null, daySource: CaptureDaySource = day ? 'user_entered' : 'unknown', serverPose=false, poseModel:PoseModel = 'full') {
    if (serverPose) progress(5,'HTTPS로 전송해 서버에서 관절을 추출하고 있습니다.');
    const {width,height,orientation,rotationAppliedDegrees,frames,configuration,inputObject,sourceHash,modelHash,profile} =
      serverPose ? await extractOnServer(teamApi,location.protocol,file,signal,poseModel) : await extractOnDevice(file,signal,progress,poseModel);
    const recording = crypto.randomUUID();
    const captured = day ? day + 'T00:00:00+09:00' : null;
    progress(90);
    return {
      requestId: recording,
      coords: { schema_version:'team-local-coords/1', recording_id: recording, subject:{id:aliasId,height_cm:captureHeight},
        capture:{mode,recorded_at:captured,width,height,orientation},pose:configuration,
        marks:{stand_start:null,stand_end:null}, frames },
      metadata:{recordedAtSource:daySource,rotationAppliedDegrees},
      bridge_context:{profile, source_sha256:sourceHash,model_sha256:modelHash,
        input_object:inputObject,image_geometry:'upright_unmirrored',clock_basis:'video_pts',frame_audit_complete:true,fresh_tracker:true}
    };
}
