import { extractOnDevice } from './device-capture';
import type { PoseModel } from '../../pose/mediapipe-model';
import type { AnalysisProgress, CaptureDaySource } from './source';

import { teamApi } from './teamApi';
import { extractOnServer } from '../../api/server-video-pose';

export function postJson(path: string, body: unknown, signal: AbortSignal) {
  return teamApi.shared<any>(path, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) }, signal);
}

export async function extractCapture(file: File, aliasId: string, recordedAt: string | null, mode: 'guided'|'fixed', signal: AbortSignal, progress: AnalysisProgress, captureHeight:number|null, daySource: CaptureDaySource = recordedAt ? 'user_entered' : 'unknown', serverPose=false, poseModel:PoseModel = 'full') {
    if (serverPose) progress(5,'HTTPS로 전송해 서버에서 관절을 추출하고 있습니다.');
    const {width,height,orientation,rotationAppliedDegrees,frames,configuration,inputObject,sourceHash,modelHash,profile} =
      serverPose ? await extractOnServer(teamApi,location.protocol,file,signal,poseModel) : await extractOnDevice(file,signal,progress,poseModel);
    const recording = crypto.randomUUID();
    progress(90);
    return {
      requestId: recording,
      coords: { schema_version:'team-local-coords/1', recording_id: recording, subject:{id:aliasId,height_cm:captureHeight},
        capture:{mode,recorded_at:recordedAt,width,height,orientation},pose:configuration,
        marks:{stand_start:null,stand_end:null}, frames },
      metadata:{recordedAtSource:daySource,rotationAppliedDegrees},
      bridge_context:{profile, source_sha256:sourceHash,model_sha256:modelHash,
        input_object:inputObject,image_geometry:'upright_unmirrored',clock_basis:'video_pts',frame_audit_complete:true,fresh_tracker:true}
    };
}
