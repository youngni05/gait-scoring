import { ApiError, type ApiClient } from './client';
import { poseModels, type PoseModel } from '../pose/mediapipe-model';

interface ServerPose {
  width: number; height: number; rotation: number; source_sha256: string; engine_version: string;
  frames: {t: number; lm: number[][] | null}[];
  model?: unknown; model_sha256?: unknown;
}

export async function extractOnServer(api: ApiClient, pageProtocol: string, file: File, signal: AbortSignal, variant: PoseModel) {
  if (new URL(api.base).protocol !== 'https:' || pageProtocol !== 'https:')
    throw Error('서버 분석은 HTTPS로 접속한 앱에서 사용할 수 있습니다.');
  const model = poseModels[variant];
  const path = variant === 'full' ? '/video-pose' : '/video-pose?model=heavy';
  try {
    const caps = await api.shared<{transport:string; max_bytes:number; model?:unknown; model_sha256?:unknown}>(path, {}, signal);
    if (caps?.transport !== 'tls-stream-v1' || !Number.isSafeInteger(caps.max_bytes) || caps.max_bytes < 1)
      throw Error('영상 전송 경로를 확인하지 못했습니다.');
    // The old server always used Full and only sent the model hash in capabilities.
    const legacyFull = variant === 'full' && caps.model === undefined;
    if ((!legacyFull && caps.model !== variant) || caps.model_sha256 !== model.sha256)
      throw Error('서버에서 ' + model.label + ' 모델을 확인하지 못했습니다.');
    if (!file.size || file.size > caps.max_bytes) throw Error('64 MiB 이하의 MP4 또는 MOV 영상을 선택해 주세요.');
    const result = await api.shared<ServerPose>(path, {
      method:'POST', headers:{'Content-Type':'application/octet-stream'}, body:file.slice(),
    }, signal, 180000);
    const legacyResult = legacyFull && result?.model === undefined && result?.model_sha256 === undefined;
    if (!result || (!legacyResult && (result.model !== variant || result.model_sha256 !== model.sha256)))
      throw Error('서버가 영상에 사용한 관절 모델을 확인하지 못했습니다.');
    return {
      width:result.width, height:result.height, orientation:result.width >= result.height ? 'landscape' : 'portrait',
      rotationAppliedDegrees:result.rotation, frames:result.frames, sourceHash:result.source_sha256, modelHash:model.sha256,
      configuration:{model:model.name, engine_version:result.engine_version, delegate:'CPU'}, inputObject:'mp.Image',
      profile:`team-server-${variant}-cpu-video/1`,
    };
  } catch (error) {
    if (error instanceof ApiError && error.status === 429) throw Error('다른 영상이 서버에서 처리 중입니다. 잠시 후 다시 시작해 주세요.');
    if (error instanceof ApiError && error.status === 422) throw Error('서버에서 영상을 읽지 못했습니다. 휴대폰 분석을 선택하거나 MP4·MOV 영상을 확인해 주세요.');
    if (error instanceof ApiError && error.status === 503) throw Error('서버에서 ' + model.label + ' 모델을 사용할 수 없습니다.');
    throw error;
  }
}
