"""Frozen ImageNet EfficientNet-B0 statement-level visual embeddings.

This is a feature extractor, not a deception classifier. Faces are selected only
when the researcher has already reviewed the face/speaker correspondence.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np

EMBEDDING_SIZE = 1280

@lru_cache(maxsize=1)
def _load_model():
    try:
        import torch
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    except Exception as exc:
        raise RuntimeError("EfficientNet dependencies are unavailable. Run INSTALL_EFFICIENTNET_CPU.bat; check PyTorch/torchvision compatibility.") from exc
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)
    model.classifier = torch.nn.Identity()
    model.eval()
    model.to("cpu")
    return torch, weights.transforms(), model

def extract_statement_embedding(video_path: str | Path, start_seconds: float, end_seconds: float,
                                sample_interval: float = 1.0, max_frames: int = 24,
                                face_box: tuple[float,float,float,float] | None = None) -> dict:
    """Return mean/std/quantile aggregated frozen 1280-D frame embeddings.

    face_box is normalized x1,y1,x2,y2 in [0,1], supplied only after human
    review. If omitted, full frames are used; callers should prefer reviewed crops.
    """
    path=Path(video_path)
    if not path.is_file(): raise FileNotFoundError(path)
    if start_seconds < 0 or end_seconds <= start_seconds or sample_interval <= 0: raise ValueError("Invalid statement interval or sampling interval")
    torch, transform, model = _load_model()
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise RuntimeError(f"Cannot open video: {path}")
    fps=float(cap.get(cv2.CAP_PROP_FPS) or 0); count=float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or count <= 0: cap.release(); raise RuntimeError("Video frame rate/duration unavailable")
    duration=count/fps
    if end_seconds > duration + .05: cap.release(); raise ValueError("Statement end exceeds video duration")
    times=np.arange(start_seconds, end_seconds, sample_interval)
    if len(times)>max_frames: times=times[np.linspace(0,len(times)-1,max_frames).astype(int)]
    vectors=[]
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC,float(t)*1000); ok, frame=cap.read()
            if not ok: continue
            if face_box is not None:
                h,w=frame.shape[:2]; x1,y1,x2,y2=face_box
                if not (0<=x1<x2<=1 and 0<=y1<y2<=1): raise ValueError("face_box must be normalized x1,y1,x2,y2")
                frame=frame[int(y1*h):max(int(y1*h)+1,int(y2*h)),int(x1*w):max(int(x1*w)+1,int(x2*w))]
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            from PIL import Image
            tensor=transform(Image.fromarray(rgb)).unsqueeze(0)
            with torch.inference_mode(): vec=model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
            if vec.shape==(EMBEDDING_SIZE,) and np.isfinite(vec).all(): vectors.append(vec)
    finally: cap.release()
    result={}
    names=[f"effb0_mean_{i:04d}" for i in range(EMBEDDING_SIZE)]+[f"effb0_std_{i:04d}" for i in range(EMBEDDING_SIZE)]
    if not vectors:
        result.update({k:np.nan for k in names}); result.update({"effb0_frames_used":0,"effb0_status":"no_valid_frames"}); return result
    arr=np.stack(vectors)
    vals=np.concatenate([arr.mean(axis=0),arr.std(axis=0)])
    result.update(dict(zip(names,vals.tolist())))
    result.update({"effb0_frames_used":len(vectors),"effb0_status":"complete"})
    return result
