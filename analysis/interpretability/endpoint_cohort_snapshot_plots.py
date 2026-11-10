"""Scientific display of one pinned frozen-cohort metadata snapshot.

Matplotlib is imported only after source/units/null validation and only when
the explicit plot API is called. No model, case arrays, reader or media loads.
Reported speaker/session/LOSO descriptions are consumed as saved, not fitted.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath

SUMMARY_SOURCE_PIN='d6478669cf8bf012142e81b770ffddaaa3dff99141756c7442a9e4132fe31839'
METHOD_PIN='927934f1aa583b51159897ebcff5b849e7a93bf4dcead3fb6aaea319e289aad1'
CLASSES=['ang','hap','neu','sad']
LOGIT_FIELDS=['target_logit_drop','low_logit_drop','random_logit_drop','target_minus_random_logit_drop','target_minus_low_logit_drop']
PP_FIELDS=['target_probability_drop_pp','low_probability_drop_pp','random_probability_drop_pp',
           'target_minus_random_probability_drop_pp','target_minus_low_probability_drop_pp']
FIELDS=LOGIT_FIELDS+PP_FIELDS

def _require(value,message):
    if not value:raise ValueError(message)
def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _hex(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
def _json(path):
    path=Path(path)
    _require(path.is_file() and not path.is_symlink() and path.stat().st_size<=4*1024*1024,'Bounded regular summary metadata required')
    return json.loads(path.read_text('utf-8'))
def _finite(value):return type(value) in [float,int] and math.isfinite(value)

def validate_snapshot_metadata(snapshot):
    """Pure source/schema/unit/null checks; no plotting dependency imports."""
    _require(snapshot.get('source_sha256')==SUMMARY_SOURCE_PIN
        and snapshot.get('work_package')=='ENDPOINT-COHORT-BATCH-SUMMARY-001'
        and snapshot.get('status')=='pinned_reader_registration_snapshot_described'
        and snapshot.get('validation_execution_authorized') is False,'Exact frozen summary_v2 source and scope required')
    body=snapshot['statistics'];rows=body['case_rows']
    _require(body.get('policy_sha256')==METHOD_PIN and body.get('authenticity_verified') is False
        and body.get('failed_or_missing_effects_imputed') is False and body.get('confidence_intervals') is None
        and body.get('p_values') is None and body.get('cohort_faithfulness_or_population_claim') is False,
        'Do not promote authenticity, impute effects or add inferential claims')
    _require(len(rows)==32 and len({r['case_id'] for r in rows})==32
        and sum(r['partition']=='train' for r in rows)==24 and sum(r['partition']=='val' for r in rows)==8,
        'Original32 unique24/8 rows required')
    for row in rows:
        parts=row['case_id'].split(':')
        _require(len(parts)==4 and parts[0]=='fold0' and parts[1]==row['partition'] and parts[3]==row['target_class'] in CLASSES,
            'Original fixed target and partition required')
        if row['status']=='complete':
            _require(all(_finite(row.get(k)) for k in FIELDS),'Complete row needs finite effects in both units')
            for field,a,b in [('target_minus_random_logit_drop','target_logit_drop','random_logit_drop'),
                ('target_minus_low_logit_drop','target_logit_drop','low_logit_drop'),
                ('target_minus_random_probability_drop_pp','target_probability_drop_pp','random_probability_drop_pp'),
                ('target_minus_low_probability_drop_pp','target_probability_drop_pp','low_probability_drop_pp')]:
                _require(math.isclose(row[field],row[a]-row[b],rel_tol=0,abs_tol=1e-12),'Saved within-unit difference differs')
        else:
            _require(all(row.get(k) is None for k in FIELDS),'Noncomplete effects must remain null, never zero')
    for partition,n,speakers in [('train',24,6),('val',8,2)]:
        saved=body['partitions'][partition]
        _require(saved['selected_n']==n and saved['units']==dict(logit='raw_fixed_target_logit_difference',probability_pp='percentage_points'),
            'Explicit logit and percentage-point units required')
        selected=[r for r in rows if r['partition']==partition]
        _require(sum(r['status']=='complete' for r in selected)==saved['complete_n'],'Saved complete denominator differs')
        for metric in ['logit','probability_pp']:
            groups=saved[metric]['speakers']
            _require(len(groups)==speakers and len({g['speaker'] for g in groups})==speakers,'All frozen speakers must remain visible')
            for group in groups:
                group_rows=[r for r in selected if r['speaker']==group['speaker']]
                _require(group['selected_n']==4 and len(group_rows)==4
                    and group['complete_n']==sum(r['status']=='complete' for r in group_rows),'Saved speaker n/4 differs')
                mean=group['primary_target_minus_random_mean']
                _require((mean is None) if group['complete_n']==0 else _finite(mean),'Missing speaker means cannot be zero-imputed')
    return snapshot

def _load_snapshot(directory,expected):
    directory=Path(directory).resolve()
    _require(_hex(expected) and _sha(directory/'manifest.json')==expected,'External frozen summary manifest pin differs')
    files=_json(directory/'manifest.json')['files'];actual=set()
    for path in directory.rglob('*'):
        _require(not path.is_symlink(),'Linked plot source refused')
        if path.is_file():actual.add(path.relative_to(directory).as_posix())
    _require(actual==set(files)|{'manifest.json'} and 1<=len(files)<=128,'Closed finite summary inventory required')
    total=0
    for name,item in files.items():
        relative=PurePosixPath(name);path=directory/name
        _require(not relative.is_absolute() and '..' not in relative.parts and ':' not in name and '\\' not in name
            and relative.suffix in ['.json','.jsonl','.csv','.md','.txt'] and path.resolve().is_relative_to(directory)
            and path.stat().st_size==item['bytes']<=4*1024*1024 and _sha(path)==item['sha256'],
            'Metadata-only summary source bytes differ')
        total+=item['bytes']
    _require(total<=16*1024*1024,'Finite metadata-only source budget required')
    return directory,files,validate_snapshot_metadata(_json(directory/'summary.json'))

def _csv_rows(rows):
    return [dict(row,logit_units='raw_fixed_target_logit_difference',probability_units='percentage_points',
        primary_endpoint='target_minus_random_logit_drop',secondary_endpoint='target_minus_random_probability_drop_pp',
        opposite_logit_probability_sign=(row['status']=='complete' and row['target_minus_random_logit_drop']*row['target_minus_random_probability_drop_pp']<0))
        for row in rows]

def _dump_csv(path,rows,fieldnames):
    with path.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fieldnames);writer.writeheader();writer.writerows(rows)

def _description(snapshot,negative,opposite):
    body=snapshot['statistics'];train=body['partitions']['train'];val=body['partitions']['val']
    lines=['# 冻结队列描述与失败案例','',
        f"训练 complete {train['complete_n']}/24、excluded {train['excluded_n']}、执行/绑定失败 {train['execution_or_binding_failure_n']}、尚无terminal {train['not_executed_n']}；验证 complete {val['complete_n']}/8。",'',
        '图中每个点是一条完整样本的固定真类target−random比较，按原类别标记；六位train说话人全部保留，横轴显示n/4。菱形是原摘要已报告的各说话人均值，虚线是原摘要的speaker宏均值，均不以未完成值补零。',
        '左列主终点为logit差，右列补充概率终点单位为pp。正值表示高候选窗的下降大于随机窗；负值仍是完整实验结果，不以概率终点替换主终点。验证没有完整结果时不绘制伪点。','',
        f'主终点负值完整案例 {len(negative)} 条；logit与概率终点严格异号 {len(opposite)} 条（零值不归为异号）。CSV保留两个原单位、状态和排除/失败原因。','']
    for metric,label in [('logit','主终点 logit'),('probability_pp','补充终点 pp')]:
        saved=train[metric];primary=saved['primary_target_minus_random']
        lines += [f'## {label}','',f"原摘要speaker宏均值：{primary['speaker_macro_mean']}。", 
            f"原摘要speaker均值范围：{primary['speaker_mean_range']}；Leave-One-Speaker-Out均值范围：{primary['leave_one_speaker_out_mean_range']}。",'',
            '| Session | complete/selected | contributing speakers | 已报告均值 |','|---|---:|---:|---:|']
        for session in saved['sessions']:
            lines.append(f"| {session['session']} | {session['complete_n']}/{session['selected_n']} | {session['contributing_speakers']} | {session['primary_target_minus_random_mean']} |")
        lines+=['']
    lines+=['以上仅为完整/数值合格/可匹配子集的描述，不是置信区间、p值、显著性或群体结论；Session与说话人数量少及排除选择性保留。原统计authenticity=False不变，本导出只消费冻结元数据，不运行模型、actualreader、case数组或媒体。两方向局部检查不构成整梯度/排名/IG/faithfulness或AV证书。',
        '验证集是否被覆盖门槛保留为未执行，以摘要状态与独立执行记录为准；此图表工具始终不授权验证执行。','']
    return '\n'.join(lines)

def plot_endpoint_cohort_snapshot(summary_directory,out_directory,*,expected_summary_manifest_sha256):
    """Bind metadata first, then one finite Agg plotting call and close figure."""
    source,inventory,snapshot=_load_snapshot(summary_directory,expected_summary_manifest_sha256)
    output=Path(out_directory).resolve()
    _require(not output.exists() and not output.is_relative_to(source),'New disjoint scientific plot directory required')
    body=snapshot['statistics'];rows=_csv_rows(body['case_rows']);train=body['partitions']['train'];val=body['partitions']['val']
    negative=[r for r in rows if r['status']=='complete' and r['target_minus_random_logit_drop']<0]
    opposite=[r for r in rows if r['opposite_logit_probability_sign']]
    # Deliberately below all source/null checks. Use only a task-owned cache;
    # no writes to the user's global Matplotlib configuration are required.
    output.mkdir(parents=True)
    config=output/'.matplotlib';config.mkdir()
    os.environ['MPLCONFIGDIR']=str(config)
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    matplotlib.rcParams['font.family']='DejaVu Sans'
    colours=['#377eb8','#e66101','#4daf4a','#984ea3'];markers=['o','s','^','v'];offsets=[-.18,-.06,.06,.18]
    speakers=[g['speaker'] for g in train['logit']['speakers']]
    fig,axes=plt.subplots(1,2,figsize=(13,5.3),sharex=True,layout='constrained')
    for ax,metric,field,label,title in zip(axes,['logit','probability_pp'],
        ['target_minus_random_logit_drop','target_minus_random_probability_drop_pp'],
        ['Target − random logit-drop difference','Target − random probability-drop difference (pp)'],
        ['Primary: fixed-target logit','Secondary: probability percentage points']):
        ax.axhline(0,color='0.65',linewidth=.8,zorder=0)
        for k,category in enumerate(CLASSES):
            selected=[r for r in rows if r['partition']=='train' and r['status']=='complete' and r['target_class']==category]
            ax.scatter([speakers.index(r['speaker'])+offsets[k] for r in selected],[r[field] for r in selected],
                label=category,color=colours[k],marker=markers[k],s=35,zorder=3)
        groups=train[metric]['speakers']
        for i,group in enumerate(groups):
            value=group['primary_target_minus_random_mean']
            if value is not None:ax.scatter([i],[value],marker='D',color='black',s=35,zorder=4)
        macro=train[metric]['primary_target_minus_random']['speaker_macro_mean']
        if macro is not None:ax.axhline(macro,color='black',linestyle='--',linewidth=1,label='reported speaker macro')
        ax.set_xticks(range(len(speakers)),[f"{g['speaker']}\n{g['complete_n']}/{g['selected_n']} complete" for g in groups])
        ax.set_xlabel('Frozen train speaker (complete/selected)');ax.set_ylabel(label);ax.set_title(title)
        ax.grid(axis='y',color='0.9',linewidth=.6);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    legend=[Line2D([0],[0],marker=markers[i],color='none',markerfacecolor=colours[i],markeredgecolor=colours[i],label=c,markersize=6) for i,c in enumerate(CLASSES)]
    legend += [Line2D([0],[0],marker='D',color='none',markerfacecolor='black',label='reported speaker mean',markersize=6),
               Line2D([0],[0],color='black',linestyle='--',label='reported speaker macro')]
    axes[0].legend(handles=legend,loc='best',fontsize=8,ncol=2,frameon=False)
    fig.suptitle(f"Fixed cohort | train complete {train['complete_n']}/24 | val {val['complete_n']}/8 (not plotted)\nComplete-case descriptive evidence; no CI, p-value or population claim",fontsize=12)
    image=output/'train_target_minus_random_by_speaker.png';fig.savefig(image,dpi=180);plt.close(fig)
    fieldnames=list(rows[0]);_dump_csv(output/'all32_case_rows.csv',rows,fieldnames)
    _dump_csv(output/'negative_primary_cases.csv',negative,fieldnames)
    _dump_csv(output/'opposite_logit_probability_sign_cases.csv',opposite,fieldnames)
    _dump_csv(output/'noncomplete_cases.csv',[r for r in rows if r['status']!='complete'],fieldnames)
    (output/'README.md').write_text(_description(snapshot,negative,opposite),encoding='utf-8')
    evidence=output/'source_summary';evidence.mkdir()
    for name in list(inventory)+['manifest.json']:
        target=evidence/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((source/name).read_bytes())
    report=dict(schema_version=1,work_package='ENDPOINT-COHORT-SNAPSHOT-PLOTS-001',source_summary_manifest_sha256=expected_summary_manifest_sha256,
        summary_source_sha256=SUMMARY_SOURCE_PIN,source_sha256=_sha(__file__),matplotlib_version=matplotlib.__version__,
        task_owned_matplotlib_cache='.matplotlib',
        complete_train=train['complete_n'],complete_val=val['complete_n'],negative_primary_cases=len(negative),
        opposite_logit_probability_sign_cases=len(opposite),group_and_range_values_copied_from_frozen_summary=True,
        statistical_authenticity_preserved_false=True,missing_effects_imputed=False,model_calls=0,actual_reader_calls=0,
        case_array_media_or_weight_reads=0,validation_execution_authorized=False,CI=None,p_values=None,
        cohort_faithfulness_or_population_claim=False,whole_research_complete=False,all_figures_closed=True)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    _require(_sha(source/'manifest.json')==expected_summary_manifest_sha256,'Frozen source changed during plot export')
    files={p.relative_to(output).as_posix():dict(bytes=p.stat().st_size,sha256=_sha(p)) for p in sorted(output.rglob('*')) if p.is_file()}
    (output/'manifest.json').write_text(json.dumps(dict(schema_version=1,files=files),indent=2)+'\n',encoding='utf-8')
    return dict(directory=str(output),plot=str(image),manifest_sha256=_sha(output/'manifest.json'),**report)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--summary-directory',required=True)
    parser.add_argument('--output-directory',required=True);parser.add_argument('--expected-summary-manifest-sha256',required=True)
    args=parser.parse_args(argv)
    print(json.dumps(plot_endpoint_cohort_snapshot(args.summary_directory,args.output_directory,
        expected_summary_manifest_sha256=args.expected_summary_manifest_sha256)))

if __name__=='__main__':main()
