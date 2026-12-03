import full from '../../../ai-module/pose-asset.json';
import heavy from '../../../ai-module/pose-asset-heavy.json';

export const poseModels = {
  full: { label: 'MediaPipe Full', name: 'pose_landmarker_full', ...full },
  heavy: { label: 'MediaPipe Heavy', name: 'pose_landmarker_heavy', ...heavy },
} as const;

export type PoseModel = keyof typeof poseModels;
