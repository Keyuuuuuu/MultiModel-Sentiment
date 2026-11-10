from pathlib import Path
import csv
from collections import Counter
import hashlib
import importlib.util
import json
import wave
import pytest

path=Path(__file__).resolve().parents[1]/"scripts/iemocap_media_preflight.py"
spec=importlib.util.spec_from_file_location("media_preflight",path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def write_wave(path,channels=1,frames=4000,rate=8000):
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),"wb") as f:
        f.setnchannels(channels);f.setsampwidth(2);f.setframerate(rate)
        f.writeframes(b"\0\0"*frames*channels)

def fixture_dataset(tmp_path):
    root=tmp_path/"IEMOCAP_full_release";root.mkdir()
    lock={}
    def register(p):
        data=p.read_bytes();name=p.relative_to(root.parent).as_posix()
        lock[name]=dict(path=name,bytes=len(data),kind="file",role="dataset",sha256=hashlib.sha256(data).hexdigest())
    for session in range(1,6):
        dialog=f"Ses0{session}F_impro01";base=root/f"Session{session}"/"dialog"
        annotation=base/"EmoEvaluation"/f"{dialog}.txt";annotation.parent.mkdir(parents=True)
        transcript=base/"transcriptions"/f"{dialog}.txt";transcript.parent.mkdir(parents=True)
        lines=[];words=[]
        for i,(suffix,label) in enumerate([("F000","ang"),("F001","exc"),("M000","neu"),("M001","sad")]):
            sid=dialog+"_"+suffix;start=i/2;end=start+.5
            lines.extend([f"[{start:.4f} - {end:.4f}] {sid} {label} [3, 3, 3]","C-E1: Neutral;"])
            words.append(f"{sid} [{start:.4f}-{end:.4f}]: spoken text")
            p=root/f"Session{session}"/"sentences"/"wav"/dialog/f"{sid}.wav"
            write_wave(p);register(p)
        lines.append(f"[2.1 - 2.5] {dialog}_F999 fru [2, 3, 4]")
        words.extend([f"{dialog}_F999 [2.1-2.5]: outside class",f"{dialog}_FXX0 [0.1-0.2]: extra nonannotated turn"])
        annotation.write_text("\n".join(lines)+"\n",encoding="utf-8");register(annotation)
        transcript.write_text("\n".join(words)+"\n",encoding="utf-8");register(transcript)
        video=base/"avi"/"DivX"/f"{dialog}.avi";video.parent.mkdir(parents=True)
        video.write_bytes(b"RIFF0000AVI ");register(video)
        dialog_wav=base/"wav"/f"{dialog}.wav";write_wave(dialog_wav,channels=2,frames=24000);register(dialog_wav)
    return root,lock,register

def fake_video(path,save_preview,progress=None):
    key=save_preview(0,b"synthetic-preview")
    return dict(fps=10,declared_frames=30,decoded_frames=30,duration_s=3,
                full_frame_decode_verified=True,decoder_timestamps_CFR_consistent=True,
                previews=[dict(path=key,frame_index=0,SHA256=m.sha(b"synthetic-preview"),bytes=17)])

@pytest.mark.parametrize("value",[
    "../IEMOCAP_full_release/a","/IEMOCAP_full_release/a","IEMOCAP_full_release/../a",
    r"IEMOCAP_full_release\a","IEMOCAP_full_release/C:a","IEMOCAP_full_release/._x",
    "IEMOCAP_full_release/a\0b","IEMOCAP_full_release//a"])
def test_unsafe_members_refused(value):
    with pytest.raises(ValueError):m.member_path(value)

def test_real_dialog_prefix_is_not_utterance_speaker():
    rows=m.parse_annotations("[1.00 - 2.00] Ses05F_impro01_M000 exc [3, 3, 3]","Ses05F_impro01")
    assert rows[0]["mapped_label"]=="hap"
    assert "C-E1" not in rows[0]["sample_id"]

@pytest.mark.parametrize("text",[
    "[2 - 1] Ses05F_impro01_F000 neu [3]",
    "[1 - 2] Ses04F_impro01_F000 neu [3]",
    "[1 - ] Ses05F_impro01_F000 neu [3]",
    "[1 - 2] Ses05F_impro01_FXX0 neu [3]"])
def test_bad_intervals_cross_dialog_and_unresolved_target_refused(text):
    with pytest.raises(ValueError):m.parse_annotations(text,"Ses05F_impro01")

def test_duplicate_main_annotations_refused():
    line="[1 - 2] Ses05F_impro01_F000 neu [3]"
    with pytest.raises(ValueError):m.parse_annotations(line+"\n"+line,"Ses05F_impro01")

def test_full_manifest_uses_actual_rows_excludes_only_declared_other_labels(tmp_path):
    root,lock,_=fixture_dataset(tmp_path)
    rows,excluded,issues=m.build_raw_manifest(root,lock)
    assert len(rows)==20 and len(excluded)==5
    assert len(issues)==5 and all(x["reason"]=="unsegmented_XX_transcript_turn_not_sample" for x in issues)
    assert Counter(r["label_name"] for r in rows)==dict.fromkeys(m.CLASSES,5)
    male=next(r for r in rows if r["sample_id"]=="Ses01F_impro01_M000")
    assert male["speaker"]=="Ses01M"
    assert all("spoken text" not in str(r) for r in rows)

def test_transcript_time_difference_is_reported_not_silently_corrected(tmp_path):
    root,lock,register=fixture_dataset(tmp_path)
    p=root/"Session1/dialog/transcriptions/Ses01F_impro01.txt"
    p.write_text(p.read_text().replace("[0.0000-0.5000]","[0.0500-0.5500]"),encoding="utf-8");register(p)
    rows,excluded,issues=m.build_raw_manifest(root,lock)
    assert len(rows)==20 and any(x["reason"]=="annotation_transcript_time_mismatch" for x in issues)
    assert rows[0]["video_start_s"]==0

def test_changed_text_SHA_stops_audit(tmp_path):
    root,lock,_=fixture_dataset(tmp_path)
    p=root/"Session1/dialog/EmoEvaluation/Ses01F_impro01.txt"
    data=p.read_bytes();p.write_bytes(data.replace(b"ang",b"neu",1))
    with pytest.raises(ValueError,match="SHA"):m.build_raw_manifest(root,lock)

def test_five_fold_protocol_is_speaker_dialog_and_session_disjoint(tmp_path):
    root,lock,_=fixture_dataset(tmp_path);rows,_,_=m.build_raw_manifest(root,lock)
    result=m.make_session_splits(rows,"a"*64)
    counts=Counter(sid for fold in result["folds"] for sid in fold["test"])
    assert set(counts.values())=={1} and len(counts)==20
    assert result["folds"][0]["group_assignments"]==dict(train=["Session3","Session4","Session5"],val=["Session2"],test=["Session1"])
    damaged=[dict(r) for r in rows];damaged[-1]["speaker"]=damaged[0]["speaker"]
    with pytest.raises(ValueError,match="leakage"):m.make_session_splits(damaged,"a"*64)

def test_wave_full_decode_and_mono_are_distinct(tmp_path):
    p=tmp_path/"stereo.wav";write_wave(p,channels=2)
    data=p.read_bytes();result=m.audit_wave(p,len(data),m.sha(data),require_mono=True)
    assert result["full_PCM_decode_verified"] and result["duration_s"]==.5
    assert result["target_mono_verified"] is False and result["issues"]==["target_wave_not_mono"]

def test_wave_truncation_or_SHA_mismatch_refused(tmp_path):
    p=tmp_path/"audio.wav";write_wave(p);data=p.read_bytes()
    with pytest.raises(ValueError,match="differ"):m.audit_wave(p,len(data),"a"*64)
    p.write_bytes(data[:-100]);data=p.read_bytes()
    with pytest.raises(ValueError,match="Truncated"):m.audit_wave(p,len(data),m.sha(data))

def test_combined_pipeline_preserves_sources_and_does_not_claim_ROI_alignment_or_training(tmp_path):
    root,lock,_=fixture_dataset(tmp_path);before={n:m.sha((root.parent/n).read_bytes()) for n in lock}
    output=tmp_path/"audit"
    result=m.audit_dataset(root,lock,output,video_scanner=fake_video)
    assert result["samples"]==20 and result["decoded_WAV_files"]==25 and result["decoded_AVI_files"]==5
    assert result["full_media_decode_verified"] is True and result["annotation_audio_video_bounds_verified"] is True
    assert not result["AV_alignment_verified"] and not result["target_speaker_ROI_verified"]
    assert not result["training_ready"] and not result["training_started"]
    assert before=={n:m.sha((root.parent/n).read_bytes()) for n in lock}
    preview=json.loads((output/"private_preview_manifest.json").read_text())
    assert preview["raw_media_do_not_cloud_archive"] is True
    assert len(list(output.glob("private_previews_session*.zip")))==5
    with (output/"target_roi_review_template.csv").open(newline="") as f:rois=list(csv.DictReader(f))
    assert len(rois)==10 and all(r["confirmed"]=="false" and not r["x0"] for r in rois)

def test_invalid_wave_is_recorded_without_dropping_sample(tmp_path):
    root,lock,register=fixture_dataset(tmp_path)
    p=root/"Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav"
    p.write_bytes(b"invalid-wave");register(p)
    output=tmp_path/"audit"
    result=m.audit_dataset(root,lock,output,video_scanner=fake_video)
    assert result["samples"]==20 and result["decoded_WAV_files"]==24
    assert result["full_media_decode_verified"] is False and result["issues"]==1

def test_existing_output_is_never_replaced(tmp_path):
    root,lock,_=fixture_dataset(tmp_path);output=tmp_path/"audit";output.mkdir()
    keep=output/"old-result";keep.write_text("preserve")
    with pytest.raises(FileExistsError):m.audit_dataset(root,lock,output,video_scanner=fake_video)
    assert keep.read_text()=="preserve"

def test_selection_lock_counts_SHA_and_duplicate_guard(tmp_path):
    root,lock,_=fixture_dataset(tmp_path);p=tmp_path/"selection.csv"
    def write(rows):
        with p.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=["path","bytes","kind","sha256","role"]);w.writeheader();w.writerows(rows)
    rows=list(lock.values());write(rows);data=p.read_bytes()
    actual=m.load_selection(p,m.sha(data),len(rows),sum(r["bytes"] for r in rows));assert len(actual)==len(rows)
    with pytest.raises(ValueError):m.load_selection(p,"a"*64,len(rows),sum(r["bytes"] for r in rows))
    write(rows+[rows[0]])
    with pytest.raises(ValueError,match="Duplicate"):m.load_selection(p,m.sha(p.read_bytes()),len(rows)+1,sum(r["bytes"] for r in rows)+rows[0]["bytes"])

def test_real_tiny_AVI_decode_and_previews(tmp_path):
    cv=pytest.importorskip("cv2");np=pytest.importorskip("numpy")
    p=tmp_path/"synthetic.avi"
    writer=cv.VideoWriter(str(p),cv.VideoWriter_fourcc(*"MJPG"),10,(64,48))
    assert writer.isOpened()
    for i in range(10):writer.write(np.full((48,64,3),i*20,dtype=np.uint8))
    writer.release();pictures=[]
    def save(index,content):
        assert content[:2]==b"\xff\xd8";pictures.append((index,content));return str(index)
    result=m.scan_video(p,save,cv=cv)
    assert result["decoded_frames"]==10 and result["full_frame_decode_verified"]
    assert len(pictures)>=3 and not result["AV_alignment_verified"]


def test_ambiguous_decoder_timestamps_never_establish_temporal_readiness(tmp_path):
    root,lock,_=fixture_dataset(tmp_path)
    def ambiguous(path,save_preview,progress=None):
        result=fake_video(path,save_preview,progress)
        result['decoder_timestamps_CFR_consistent']=False
        return result
    result=m.audit_dataset(root,lock,tmp_path/'audit',video_scanner=ambiguous)
    assert result['full_media_decode_verified'] is True
    assert result['annotation_audio_video_bounds_verified'] is False
    assert result['issues']==5 and result['AV_alignment_verified'] is False


def test_video_decode_failure_is_reported_without_silent_cohort_change(tmp_path):
    root,lock,_=fixture_dataset(tmp_path)
    def fail(path,save_preview,progress=None):raise ValueError('synthetic codec failure')
    result=m.audit_dataset(root,lock,tmp_path/'audit',video_scanner=fail)
    assert result['samples']==20 and result['decoded_AVI_files']==0
    assert result['full_media_decode_verified'] is False and result['training_ready'] is False
    assert result['issues']==5


def test_official_untimed_turns_are_retained_without_fabricated_sample_or_time(tmp_path):
    root,lock,register=fixture_dataset(tmp_path)
    p=root/"Session1/dialog/transcriptions/Ses01F_impro01.txt"
    p.write_text("F :Here you go.\n"+p.read_text()+"M:\n",encoding="utf-8");register(p)
    rows,excluded,issues=m.build_raw_manifest(root,lock)
    assert len(rows)==20 and len(excluded)==5
    turns=[x for x in issues if x["reason"]=="untimed_transcript_speaker_turn_not_sample"]
    assert len(turns)==2 and turns[0]["source_line"]==1
    assert turns[0]["speaker"]=="F" and turns[1]["empty_text"] is True
    assert turns[0]["text_sha256"]==m.sha(b"Here you go.")
    assert all("sample_id" not in x and "start" not in x for x in turns)


def test_unknown_transcript_line_still_refused_with_dialog_and_line():
    with pytest.raises(ValueError,match="Ses05F_impro01:2"):
        m.parse_transcripts("F: retained\nunknown unstructured record", "Ses05F_impro01", [])


def test_untimed_turns_require_explicit_evidence_sink():
    with pytest.raises(ValueError):m.parse_transcripts("F: no silent discard", "Ses05F_impro01")


def test_official_XX_auxiliary_duplicates_empty_and_reversed_interval_retained():
    dialog="Ses05M_impro06";aux=[]
    text="\n".join([dialog+"_F000 [1-2]: real",dialog+"_FXX0 [3-4]: ",
        dialog+"_FXX0 [4-5]: additional",dialog+"_FXX2 [120.9121-120.4741]: source defect"])
    rows=m.parse_transcripts(text,dialog,aux,required_ids={dialog+"_F000"})
    assert list(rows)==[dialog+"_F000"] and len(aux)==3
    assert aux[0]["empty_text"] and aux[0]["source_id"]==aux[1]["source_id"]
    assert aux[2]["interval_valid"] is False and aux[2]["start"]>aux[2]["end"]


def test_XX_annotation_cannot_be_silently_reclassified_as_auxiliary():
    with pytest.raises(ValueError,match="Annotated ID"):
        m.parse_transcripts("Ses05F_impro01_FXX0 [1-2]: text","Ses05F_impro01",[],
                            required_ids={"Ses05F_impro01_FXX0"})


def test_required_numeric_transcript_duplicate_and_interval_still_refused():
    line="Ses05F_impro01_F000 [1-2]: text"
    with pytest.raises(ValueError):m.parse_transcripts(line+"\n"+line,"Ses05F_impro01",[])
    with pytest.raises(ValueError):m.parse_transcripts("Ses05F_impro01_F000 [2-1]: text","Ses05F_impro01",[])


def test_auxiliary_records_are_kept_in_evidence_but_do_not_invent_sample_bounds(tmp_path):
    root,lock,register=fixture_dataset(tmp_path)
    p=root/"Session1/dialog/transcriptions/Ses01F_impro01.txt"
    p.write_text(p.read_text()+"F :Untimed original turn\nM:\n",encoding="utf-8");register(p)
    result=m.audit_dataset(root,lock,tmp_path/"audit",video_scanner=fake_video)
    evidence=json.loads((tmp_path/"audit/issues.json").read_text())
    assert result["samples"]==20 and result["issues"]==0
    assert result["annotation_audio_video_bounds_verified"] is True
    assert result["source_auxiliary_record_count"]==len(evidence["source_auxiliary_records"])==7
    assert result["AV_alignment_verified"] is False and result["training_ready"] is False
