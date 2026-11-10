"""Read-only IEMOCAP selected-media audit core; no power, fit or extraction API.

A future finite controller must bind the exact R1 evidence, source bundle and
deadline. A completed audit deliberately does not approve speaker ROIs or AV
synchronization. Preview ZIPs contain raw dataset images and stay private.
"""
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import wave
import zipfile

ROOT_NAME = "IEMOCAP_full_release"
CLASSES = ["ang", "hap", "neu", "sad"]
ANNOTATION = re.compile(r"^\[\s*([0-9]+(?:\.[0-9]+)?)\s*-\s*([0-9]+(?:\.[0-9]+)?)\s*\]\s+(\S+)\s+(\w+)\s+\[")
TRANSCRIPT = re.compile(r"^(\S+)\s+\[\s*([0-9]+(?:\.[0-9]+)?)\s*-\s*([0-9]+(?:\.[0-9]+)?)\s*\]:\s*(.*)$")
DIALOG = re.compile(r"Ses0([1-5])[FM]_(impro|script)[A-Za-z0-9_]*")

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(data):
    return hashlib.sha256(data).hexdigest()

def safe_path(path):
    path = Path(path)
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Symlink path refused")
    return path

def member_path(value):
    p = PurePosixPath(value)
    if (not value or "\x00" in value or "\\" in value or ":" in value or
            p.is_absolute() or ".." in p.parts or p.parts[0] != ROOT_NAME or
            p.as_posix() != value or any(part.startswith("._") for part in p.parts)):
        raise ValueError("Unsafe or metadata member")
    return p

def new_json(path, value):
    path = safe_path(path)
    with path.open("x",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.write("\n")

def load_selection(path, expected_sha256, expected_count, expected_bytes):
    data = safe_path(path).read_bytes()
    if sha(data) != expected_sha256:
        raise ValueError("Locked selection SHA differs")
    rows = {}
    for row in csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")):
        name = row["path"];member_path(name)
        if name in rows or row["kind"] != "file" or row["role"] != "dataset":
            raise ValueError("Duplicate/non-file/non-dataset selection")
        size = int(row["bytes"])
        if size < 1 or re.fullmatch(r"[a-f0-9]{64}",row["sha256"]) is None:
            raise ValueError("Nonempty exact selected identity required")
        rows[name] = dict(row,bytes=size)
    if len(rows) != expected_count or sum(r["bytes"] for r in rows.values()) != expected_bytes:
        raise ValueError("Locked selection count/bytes differ")
    return rows

def source_file(root, name, lock):
    root = safe_path(root)
    member_path(name)
    if root.name != ROOT_NAME or name not in lock:
        raise ValueError("Unregistered dataset root/member")
    p = safe_path(root.parent.joinpath(*PurePosixPath(name).parts))
    if not p.resolve().is_relative_to(root.resolve()) or not p.is_file():
        raise ValueError("Missing or escaping selected source")
    if p.stat().st_size != lock[name]["bytes"]:
        raise ValueError("Selected source size differs")
    return p

def stable_signature(path):
    s = safe_path(path).stat()
    return s.st_size,s.st_mtime_ns

def text_source(root,name,lock):
    p = source_file(root,name,lock);before = stable_signature(p)
    data = p.read_bytes()
    if sha(data) != lock[name]["sha256"] or stable_signature(p) != before:
        raise ValueError("Text source changed or SHA differs")
    return data.decode("utf-8-sig")

def parse_annotations(text, dialog):
    match = DIALOG.fullmatch(dialog)
    if match is None:
        raise ValueError("Unexpected dialog ID")
    records = [];seen = set()
    for line_number,line in enumerate(text.splitlines(),1):
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        m = ANNOTATION.match(line)
        if m is None:
            if line.startswith("["):
                raise ValueError("Malformed main emotion annotation")
            continue # Individual evaluator details are not separate samples.
        start,end,sid,emotion = m.groups();start,end = float(start),float(end)
        if not math.isfinite(start+end) or start < 0 or end <= start:
            raise ValueError("Invalid annotation interval")
        if not sid.startswith(dialog+"_") or sid in seen:
            raise ValueError("Duplicate or cross-dialog annotation ID")
        seen.add(sid)
        mapped = "hap" if emotion == "exc" else emotion
        suffix = sid.rsplit("_",1)[-1]
        if mapped in CLASSES and re.fullmatch(r"[FM][0-9]+",suffix) is None:
            raise ValueError("Target utterance speaker suffix unresolved")
        records.append(dict(sample_id=sid,start=start,end=end,original_label=emotion,
                            mapped_label=mapped,source_line=line_number))
    if not records:
        raise ValueError("No main annotations")
    return records

def parse_transcripts(text,dialog,auxiliary_lines=None,required_ids=None):
    rows = {}
    for line_number,line in enumerate(text.splitlines(),1):
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        m = TRANSCRIPT.fullmatch(line)
        if m is None:
            # Original release also contains untimed F:/M: speaker turns. Keep
            # an explicit source-line/hash record; never invent an utterance ID
            # or infer a timestamp from neighboring turns.
            untimed = re.fullmatch(r"([FM])\s*:\s*(.*)",line)
            if untimed is None or auxiliary_lines is None:
                raise ValueError(f"Malformed transcript line {dialog}:{line_number}")
            who,words = untimed.groups()
            auxiliary_lines.append(dict(record_type="untimed_speaker_turn",source_line=line_number,speaker=who,
                text_sha256=sha(words.encode("utf-8")),empty_text=not bool(words.strip())))
            continue
        sid,start,end,words = m.groups();start,end = float(start),float(end)
        if not sid.startswith(dialog+"_"):
            raise ValueError(f"Cross-dialog transcript {dialog}:{line_number}")
        # XX turns are additional non-segmented transcript records, including
        # repeated IDs and one reversed interval in the original release.
        # Preserve every line as auxiliary evidence, never collapse duplicates
        # into a sample or repair the source interval.
        if auxiliary_lines is not None and re.fullmatch(r"[FM]XX[0-9]+",sid.rsplit("_",1)[-1]):
            if required_ids is not None and sid in required_ids:
                raise ValueError("Annotated ID cannot be treated as auxiliary")
            auxiliary_lines.append(dict(record_type="unsegmented_XX_turn",source_line=line_number,
                source_id=sid,speaker=sid.rsplit("_",1)[-1][0],start=start,end=end,
                interval_valid=bool(math.isfinite(start+end) and start>=0 and end>start),
                text_sha256=sha(words.encode("utf-8")),empty_text=not bool(words.strip())))
            continue
        if not math.isfinite(start+end) or sid in rows or start < 0 or end <= start or not words.strip():
            raise ValueError(f"Invalid or duplicate transcript {dialog}:{line_number}")
        rows[sid] = dict(start=start,end=end,line=line_number)
    if not rows:
        raise ValueError("No transcript rows")
    return rows

def build_raw_manifest(root,lock,timestamp_tolerance=.01,require_five_sessions=True):
    root = Path(root);records = [];excluded = [];issues = [];all_ids = set()
    annotation_files = [name for name in sorted(lock)
        if re.fullmatch(r"IEMOCAP_full_release/Session[1-5]/dialog/EmoEvaluation/[^/]+\.txt",name)]
    if not annotation_files:
        raise ValueError("No original main emotion files")
    for name in annotation_files:
        parts = PurePosixPath(name).parts;session = parts[1];dialog = PurePosixPath(name).stem
        if DIALOG.fullmatch(dialog) is None or session != "Session"+dialog[4]:
            raise ValueError("Session/dialog mismatch")
        transcript = f"{ROOT_NAME}/{session}/dialog/transcriptions/{dialog}.txt"
        parsed = parse_annotations(text_source(root,name,lock),dialog)
        untimed = []
        words = parse_transcripts(text_source(root,transcript,lock),dialog,untimed,
                                  required_ids={row["sample_id"] for row in parsed})
        issues.extend(dict(reason=("untimed_transcript_speaker_turn_not_sample"
            if row["record_type"]=="untimed_speaker_turn" else "unsegmented_XX_transcript_turn_not_sample"),
            transcript_source=transcript,**row) for row in untimed)
        video = f"{ROOT_NAME}/{session}/dialog/avi/DivX/{dialog}.avi"
        source_file(root,video,lock)
        for item in parsed:
            sid = item["sample_id"]
            if sid in all_ids:
                raise ValueError("Duplicate corpus annotation ID")
            all_ids.add(sid)
            if item["mapped_label"] not in CLASSES:
                excluded.append(dict(sample_id=sid,original_label=item["original_label"],
                                     reason="outside_locked_full4_label_protocol",annotation_source=name))
                continue
            if sid not in words:
                issues.append(dict(sample_id=sid,reason="missing_transcript"))
            elif max(abs(words[sid][k]-item[k]) for k in ("start","end")) > timestamp_tolerance:
                issues.append(dict(sample_id=sid,reason="annotation_transcript_time_mismatch",
                                   annotation=[item["start"],item["end"]],
                                   transcript=[words[sid]["start"],words[sid]["end"]]))
            audio = f"{ROOT_NAME}/{session}/sentences/wav/{dialog}/{sid}.wav"
            source_file(root,audio,lock)
            # The dialog prefix identifies the marker wearer, not the utterance speaker.
            speaker = dialog[:5]+sid.rsplit("_",1)[-1][0]
            records.append(dict(sample_id=sid,dataset="iemocap",label=CLASSES.index(item["mapped_label"]),
                label_name=item["mapped_label"],original_label=item["original_label"],speaker=speaker,
                session=session,group_id=session,dialog_id=dialog,
                subset="improvised" if "_impro" in dialog else "scripted",
                audio_path=str(source_file(root,audio,lock)),audio_member=audio,
                video_path=str(source_file(root,video,lock)),video_member=video,
                audio_start_s=0.0,video_start_s=item["start"],duration_s=item["end"]-item["start"],
                annotation_source=name,annotation_source_sha256=lock[name]["sha256"],
                transcript_source=transcript,transcript_source_sha256=lock[transcript]["sha256"]))
    if not records:
        raise ValueError("Empty four-class cohort")
    sessions = {r["session"] for r in records}
    if require_five_sessions and sessions != {f"Session{i}" for i in range(1,6)}:
        raise ValueError("All five actual sessions required")
    for session in sorted(sessions):
        if {r["label_name"] for r in records if r["session"]==session} != set(CLASSES):
            issues.append(dict(session=session,reason="missing_class_in_session"))
    return sorted(records,key=lambda r:r["sample_id"]),excluded,issues

def make_session_splits(records,manifest_sha256):
    ids = [r["sample_id"] for r in records]
    if not records or len(set(ids)) != len(ids):
        raise ValueError("Unique nonempty cohort required")
    if {r["session"] for r in records} != {f"Session{i}" for i in range(1,6)}:
        raise ValueError("Five sessions required")
    folds = []
    for i in range(5):
        test,val = f"Session{i+1}",f"Session{(i+1)%5+1}"
        fold = dict(fold=i,train=[],val=[],test=[])
        for row in sorted(records,key=lambda r:r["sample_id"]):
            part = "test" if row["session"]==test else "val" if row["session"]==val else "train"
            fold[part].append(row["sample_id"])
        by_id = {r["sample_id"]:r for r in records}
        for field in ("sample_id","speaker","session","dialog_id"):
            groups = [{by_id[sid][field] for sid in fold[p]} for p in ("train","val","test")]
            if any(groups[a]&groups[b] for a,b in ((0,1),(0,2),(1,2))):
                raise ValueError("Sample/speaker/session/dialog leakage")
        for part in ("train","val","test"):
            if {by_id[sid]["label_name"] for sid in fold[part]} != set(CLASSES):
                raise ValueError("All four classes required in each partition")
        fold["group_assignments"] = {p:sorted({by_id[sid]["session"] for sid in fold[p]})
                                     for p in ("train","val","test")}
        folds.append(fold)
    return dict(schema_version=1,dataset="iemocap",classes=CLASSES,seed=2026,
                protocol="iemocap_full4_3train_1val_1test_sessions_v1",
                manifest_sha256=manifest_sha256,folds=folds,
                selection_policy="Validation only; test after scheme lock, once per scheme")

def audit_wave(path,expected_bytes,expected_sha256,require_mono=False,max_bytes=512*1024**2):
    path = safe_path(path);before = stable_signature(path)
    if before[0] != expected_bytes or before[0] > max_bytes:
        raise ValueError("Wave size not bounded by selected identity")
    data = path.read_bytes()
    if sha(data) != expected_sha256:
        raise ValueError("Wave bytes differ from locked selection")
    with wave.open(io.BytesIO(data),"rb") as f:
        channels,width,rate,frames = f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes()
        if f.getcomptype() != "NONE" or channels < 1 or width not in (1,2,3,4) or rate < 1 or frames < 1:
            raise ValueError("Unsupported/empty PCM wave")
        decoded = 0
        while True:
            block = f.readframes(65536)
            if not block:break
            decoded += len(block)
        if decoded != frames*channels*width:
            raise ValueError("Truncated PCM wave")
    if stable_signature(path) != before:
        raise ValueError("Wave changed during audit")
    return dict(bytes=before[0],SHA256=expected_sha256,frames=frames,rate=rate,channels=channels,
                sample_width=width,duration_s=frames/rate,full_PCM_decode_verified=True,
                target_mono_verified=(channels==1),require_target_mono=require_mono,
                issues=["target_wave_not_mono"] if require_mono and channels!=1 else [])

def scan_video(path,save_preview,*,cv=None,maximum_dimension=640,preview_quality=80,progress=None):
    if cv is None:
        import cv2 as cv
    path = safe_path(path);before = stable_signature(path)
    capture = cv.VideoCapture(str(path))
    try:
        fps = float(capture.get(cv.CAP_PROP_FPS));declared = int(capture.get(cv.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0 or declared < 1:
            raise ValueError("Video header/decoder unavailable")
        wanted = {round((declared-1)*fraction) for fraction in (.01,.25,.5,.75,.99)}
        count = 0;shape = None;previews = [];last_time = None;max_step_error = 0;timestamp_valid = True
        while True:
            ok,frame = capture.read()
            if not ok:break
            if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("Invalid decoded RGB/BGR frame")
            if shape is None:shape=tuple(frame.shape)
            if tuple(frame.shape) != shape:
                raise ValueError("Changing video frame geometry")
            source_time = float(capture.get(cv.CAP_PROP_POS_MSEC))/1000
            if not math.isfinite(source_time) or source_time < 0:
                timestamp_valid = False
            elif last_time is not None:
                step = source_time-last_time
                if step <= 0:timestamp_valid=False
                max_step_error = max(max_step_error,abs(step-1/fps))
            last_time = source_time
            if count in wanted:
                height,width = frame.shape[:2]
                scale = min(1.0,maximum_dimension/max(height,width))
                preview = frame if scale==1 else cv.resize(frame,(max(1,round(width*scale)),max(1,round(height*scale))))
                encoded_ok,data = cv.imencode(".jpg",preview,[int(cv.IMWRITE_JPEG_QUALITY),preview_quality])
                if not encoded_ok:
                    raise ValueError("Preview encoding failed")
                content = data.tobytes()
                if len(content)>256*1024:
                    raise ValueError("Preview exceeded bounded image size")
                preview_id = save_preview(count,content)
                previews.append(dict(path=preview_id,frame_index=count,declared_time_s=count/fps,
                                     decoder_reported_time_s=source_time,SHA256=sha(content),bytes=len(content)))
            count += 1
            if progress and count%500==0:progress(count,declared)
        if count != declared or not previews:
            raise ValueError("Incomplete video decode/frame-count mismatch")
        if stable_signature(path) != before:
            raise ValueError("Video changed during audit")
        cfr = bool(timestamp_valid and max_step_error <= max(.002,.02/fps))
        return dict(bytes=before[0],fps=fps,declared_frames=declared,decoded_frames=count,
                    width=shape[1],height=shape[0],duration_s=count/fps,
                    full_frame_decode_verified=True,decoder_timestamps_CFR_consistent=cfr,
                    timestamp_claim="Decoder-reported timestamps; independent AV anchor review still required",
                    maximum_step_error_s=max_step_error,previews=previews,
                    target_speaker_ROI_verified=False,AV_alignment_verified=False)
    finally:
        capture.release()

def write_lines(path,rows):
    with safe_path(path).open("x",encoding="utf-8",newline="\n") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n")

def audit_dataset(root,lock,output,*,video_scanner=scan_video,publish=None,
                  duration_tolerance=.25,require_five_sessions=True):
    root=Path(root);output=safe_path(output);output.mkdir(parents=True,exist_ok=False)
    records,excluded,issues=build_raw_manifest(root,lock,require_five_sessions=require_five_sessions)
    auxiliary_reasons={"untimed_transcript_speaker_turn_not_sample","unsegmented_XX_transcript_turn_not_sample"}
    auxiliary=[r for r in issues if r.get("reason") in auxiliary_reasons]
    issues=[r for r in issues if r.get("reason") not in auxiliary_reasons]
    manifest_path=output/"raw_manifest.jsonl";write_lines(manifest_path,records)
    digest=sha(manifest_path.read_bytes())
    splits=make_session_splits(records,digest)
    new_json(output/"session_splits.json",splits);write_lines(output/"excluded_labels.jsonl",excluded)
    summary=dict(raw_manifest_sha256=digest,samples=len(records),class_counts=dict(Counter(r["label_name"] for r in records)),
                 session_counts=dict(Counter(r["session"] for r in records)),excluded_label_records=len(excluded),
                 media_decode_verified=False,target_speaker_ROI_verified=False,AV_alignment_verified=False)
    new_json(output/"raw_manifest_summary.json",summary)
    wavs={};videos={};preview_rows=[]
    def update(phase,**fields):
        if publish:publish(dict(at=now(),phase=phase,**fields))
    with (output/"wave_audit.jsonl").open("x",encoding="utf-8") as audit:
        names=[n for n in sorted(lock) if n.lower().endswith(".wav")]
        for index,name in enumerate(names,1):
            update("wave_decode",files_done=index-1,files_total=len(names),member=name)
            p=source_file(root,name,lock)
            try:
                value=audit_wave(p,lock[name]["bytes"],lock[name]["sha256"],require_mono="/sentences/wav/" in name)
                wavs[name]=value
                issues.extend(dict(member=name,reason=x) for x in value["issues"])
            except Exception as error:
                value=dict(error_class=type(error).__name__,error=str(error),full_PCM_decode_verified=False)
                issues.append(dict(member=name,reason="wave_decode_failed",details=value))
            audit.write(json.dumps(dict(member=name,**value),ensure_ascii=False)+"\n");audit.flush()
    archives={}
    try:
        for session in range(1,6):
            archives[f"Session{session}"]=zipfile.ZipFile(output/f"private_previews_session{session}.zip","x",compression=zipfile.ZIP_STORED)
        with (output/"video_audit.jsonl").open("x",encoding="utf-8") as audit:
            names=[n for n in sorted(lock) if n.lower().endswith(".avi")]
            for index,name in enumerate(names,1):
                update("video_decode",files_done=index-1,files_total=len(names),member=name)
                path=PurePosixPath(name);session=path.parts[1];dialog=path.stem
                def save(frame_index,content):
                    preview=f"{dialog}/frame_{frame_index:08d}.jpg"
                    archive=archives[session]
                    if archive.fp.tell()+len(content)>24*1024**2:
                        raise ValueError("Private preview archive exceeds bounded session size")
                    archive.writestr(preview,content)
                    return f"private_previews_{session.lower()}.zip::{preview}"
                try:
                    value=video_scanner(source_file(root,name,lock),save,
                        progress=lambda done,total:update("video_decode_frames",member=name,frames_done=done,frames_total=total))
                    videos[name]=value
                    if value.get("decoder_timestamps_CFR_consistent") is not True:
                        issues.append(dict(member=name,reason="video_decoder_timestamps_unverified"))
                    preview_rows.extend(dict(video_member=name,dialog_id=dialog,session=session,**p) for p in value["previews"])
                except Exception as error:
                    value=dict(error_class=type(error).__name__,error=str(error),full_frame_decode_verified=False)
                    issues.append(dict(member=name,reason="video_decode_failed",details=value))
                audit.write(json.dumps(dict(member=name,**value),ensure_ascii=False)+"\n");audit.flush()
    finally:
        for archive in archives.values():archive.close()
    for row in records:
        a=wavs.get(row["audio_member"]);v=videos.get(row["video_member"])
        if a and abs(a["duration_s"]-row["duration_s"])>duration_tolerance:
            issues.append(dict(sample_id=row["sample_id"],reason="audio_annotation_duration_mismatch",
                               audio_duration_s=a["duration_s"],annotation_duration_s=row["duration_s"]))
        if v and row["video_start_s"]+row["duration_s"]>v["duration_s"]+duration_tolerance:
            issues.append(dict(sample_id=row["sample_id"],reason="annotation_exceeds_video_end"))
    with (output/"target_roi_review_template.csv").open("x",encoding="utf-8",newline="") as f:
        fields=["dialog_id","speaker","video_member","x0","y0","x1","y1","confirmed","identity_evidence","timing_anchor_evidence"]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for dialog,speaker,video in sorted({(r["dialog_id"],r["speaker"],r["video_member"]) for r in records}):
            writer.writerow(dict(dialog_id=dialog,speaker=speaker,video_member=video,confirmed="false"))
    new_json(output/"private_preview_manifest.json",dict(raw_media_do_not_cloud_archive=True,files=preview_rows))
    new_json(output/"issues.json",dict(issues=issues,source_auxiliary_records=auxiliary))
    result=dict(at=now(),audit_stage_completed=True,samples=len(records),class_counts=summary["class_counts"],
                session_counts=summary["session_counts"],raw_manifest_sha256=digest,
                decoded_WAV_files=len(wavs),decoded_AVI_files=len(videos),issues=len(issues),
                source_auxiliary_record_count=len(auxiliary),
                full_media_decode_verified=(
                    len(wavs)==len([n for n in lock if n.lower().endswith(".wav")]) and
                    len(videos)==len([n for n in lock if n.lower().endswith(".avi")]) and
                    all(v.get("full_frame_decode_verified") is True for v in videos.values())
                ),
                annotation_audio_video_bounds_verified=not issues,
                AV_alignment_verified=False,target_speaker_ROI_verified=False,
                training_ready=False,training_started=False,raw_source_preserved=True,
                note="Complete decode and temporal bounds do not establish target identity or perceptual AV alignment")
    new_json(output/"media_audit_summary.json",result)
    return result
