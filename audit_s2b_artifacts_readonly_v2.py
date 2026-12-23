#!/usr/bin/env python3
"""Read-only S2-B evidence audit. Does not train, rewrite, or modify experiment files."""
import argparse, ast, hashlib, json, sys, textwrap
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

FOLDS = [('0059','0085'),('0017','0061','0089'),('0042','0086','0092'),('0015','0052','0058'),('0003','0073')]
FOLD_OF = {s:i for i, ss in enumerate(FOLDS) for s in ss}
KEYS = ('scene_token','sample_idx','horizon','patch_r','patch_c')
METHODS = ('Ego','Official_OR','V2_HARD','E1','F3','F4')
REGIONS = {'30m':(70,130),'100m':(0,200)}
EXPECTED_HISTORY_SHA = '0d7fabe6fd048280a0dc3ebcf696b062a1eaa8372d2b47866fc94ed0e8757b8c'
EXPECTED_DEFINITION_SHA = {
 'V2UtilityPredictor':'d92ca31e6e2a942794fd83c9acc9cf345b968232292b9ab93cdbf1563a5d2849',
 'BinaryAttenuationPredictor':'899867636fb2f4170641fb589c040a795e1aacfb8a088b7ec698efcee29dfb03',
 'seed_all':'c02824ff6d26628765e224fb2fb61d9c9064766a7a14da7af98b91a934c9e561',
 'fit_v2':'5e1e395f2dc121504b446bd8950393577e48e721d428e52b7ad9fd69afe9f89d',
 'fit_e1':'f2b1e9b61290f79c24dc5e24ec9e4196457b0dc8450634c1b94cefcbc6f87a1a',
 'fit_f3':'1b7be792a4ba0c34a504d153d51eae34b7875c02fb7e6cc35c8d8a72d298dc59',
 'gates_from':'f28caa3763b906937ef990f43e2b1480cd58eecce043113669367669d897b391'
}
EXPECTED_S2A = {
 'f4_inputs.npz':'548caa2f3a39a7b65d28bd68477c1853c72b6b872cee69f813ef5a97573c9a8f',
 'del_index.npz':'8c0ba807b4ddf68da84c768c3a0c10a3535ccc58ef5e533d565708e8bd49578b',
 'effective_frames.json':'62424189259a3a28b447a7fdc3be9cbfe1cff647cdec02e765fc41cd24516895',
 'scene_statistics.json':'cb8af8f311e36753f0bba00289037dfb9fc150e54ffd3bca46e6c6ffca1d56a2',
}
EXPECTED_SUMMARY = {'frames':361,'paired_frames':353,'raw_add':580316,'raw_del':435358,'missing_del':0,'del_action':435358,'del_supervised':435358,'delete_positive':264007,'keep_negative':171351,'f4_rows':85170,'del_rows':64252}
EXPECTED_FRAME_FOLDS = {0:64,1:61,2:75,3:94,4:67}
EXPECTED_ROW_FOLDS = {0:17886,1:17234,2:16579,3:17738,4:15733}
THR = np.float32(.1)
DR, DC = np.divmod(np.arange(16),4)


def need(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''):
            h.update(b)
    return h.hexdigest()


def npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def close(a,b, tol=1e-10):
    return abs(float(a)-float(b)) <= tol


def metric(c):
    tp,fp,fn=map(int,c)
    den=tp+fp+fn
    return {'tp':tp,'fp':fp,'fn':fn,
            'iou':tp/den if den else None,
            'recall':tp/(tp+fn) if tp+fn else None,
            'precision':tp/(tp+fp) if tp+fp else None}


def aggregate_counts(counts, rows):
    return {name:{region:metric(counts[rows,m,q].sum(axis=0))
                  for q,region in enumerate(REGIONS)}
            for m,name in enumerate(METHODS)}


def compare_metric_tree(actual, expected, where):
    for method in METHODS:
        for region in REGIONS:
            for k,v in expected[method][region].items():
                need(k in actual[method][region], f'{where}: missing {method}/{region}/{k}')
                av=actual[method][region][k]
                if isinstance(v, (int,np.integer)):
                    need(int(av)==int(v), f'{where}: mismatch {method}/{region}/{k}: {av} != {v}')
                else:
                    need(close(av,v,1e-10), f'{where}: mismatch {method}/{region}/{k}: {av} != {v}')


def gather(a, xy):
    if len(xy)==0:
        return np.empty((0,16), dtype=a.dtype)
    h,r,c=xy.T
    return a[h[:,None],r[:,None]*4+DR,c[:,None]*4+DC]


def run(args):
    root=args.root.resolve(); out=args.run.resolve()
    report={'status':'RUNNING','run':str(out),'checks':{},'notes':[]}
    def ok(name, detail=None):
        report['checks'][name]={'status':'PASS','detail':detail}
    protocol=json.loads((out/'protocol.json').read_text())
    summary=json.loads((out/'summary.json').read_text())
    need(protocol.get('status')=='PASS' and protocol.get('stage')=='S2-B','protocol status/stage not PASS')
    need(summary.get('status')=='PASS' and summary.get('stage')=='S2-B','summary status/stage not PASS')
    need(protocol.get('val_test_accessed') is False and summary.get('val_test_accessed') is False,'Val/Test access flag is not false')
    need(protocol.get('backbone_forward') is False,'backbone_forward flag is not false')
    need(protocol.get('tf32') is False,'TF32 must be disabled by protocol')
    need(
        tuple(tuple(x) for x in protocol.get('folds', []))
        == tuple(tuple(x) for x in FOLDS),
        'protocol fold definition mismatch'
    )
    need(protocol.get('input_sha256')==EXPECTED_S2A,'protocol S2-A hash manifest mismatch')
    need(protocol.get('historical_definitions_verified')==EXPECTED_DEFINITION_SHA,'protocol historical definition fingerprint manifest mismatch')
    need(summary.get('full_train_f4_fitted') is False and summary.get('del_predictors_trained') is False,'unexpected full-fit/DEL-training flag')
    ok('protocol_scope', {'val_test_accessed':False,'backbone_forward':False,'tf32':False,'full_train_f4_fitted':False,'del_predictors_trained':False})

    hist=Path(args.historical).resolve() if args.historical else Path(protocol['source_history']).resolve()
    need(hist.is_file(),'historical F4 script missing at audit time')
    actual_hist_sha=sha(hist)
    need(actual_hist_sha==protocol['history_sha256'],'historical F4 SHA does not match protocol')
    need(protocol.get('reviewed_history_sha256')==EXPECTED_HISTORY_SHA,'reviewed historical SHA mismatch')
    source=hist.read_text(encoding='utf-8')
    tree=ast.parse(source)
    top={node.name:node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))}
    assignments={}
    for node in tree.body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name): assignments[target.id]=node.value
    config_node=assignments['CONFIG']
    need(isinstance(config_node,ast.Call) and isinstance(config_node.func,ast.Name) and config_node.func.id=='dict','historical CONFIG declaration format changed')
    config={kw.arg:ast.literal_eval(kw.value) for kw in config_node.keywords}
    need(config=={
      'v2_epochs':9,'e1_epochs':14,'v2_lr':.001,'e1_lr':.0005,'v2_batch':2048,'e1_batch':512,
      'weight_decay':.0001,'dropout':.1,'lambda_sign':.5,'target_scale':100.,'smoothl1_beta':1.,
      'grad_clip':5.,'seed':2026,'attenuation_threshold':.5,'readmission_fraction':.2,'weak_gate':.1
    },'historical CONFIG differs from reviewed protocol')
    need(ast.literal_eval(assignments['FOLDS'])==FOLDS,'historical FOLDS differ from reviewed protocol')
    actual_defs={}
    for name,expected in EXPECTED_DEFINITION_SHA.items():
        need(name in top,f'historical source missing definition {name}')
        segment=textwrap.dedent(ast.get_source_segment(source,top[name])).strip()
        actual_defs[name]=hashlib.sha256(segment.encode('utf-8')).hexdigest()
        need(actual_defs[name]==expected,f'historical definition fingerprint mismatch: {name}')
    history_full_sha_note = 'matches pinned full-file SHA' if actual_hist_sha==EXPECTED_HISTORY_SHA else 'full-file SHA differs from pinned reference; all required definitions/config/folds match and runtime protocol SHA matches'
    if actual_hist_sha!=EXPECTED_HISTORY_SHA:
        report['notes'].append(history_full_sha_note)
    ok('historical_source', {'path':str(hist),'sha256':actual_hist_sha,'full_file_reference':history_full_sha_note,'definition_fingerprints':'7/7 exact'})

    script=Path(args.script).resolve() if args.script else root/'G0-G1-G2/V3/V3-0D-3_unified_del_learning/scripts/v3_s2_f4_new.py'
    if script.is_file():
        actual_script_sha=sha(script)
        need(actual_script_sha==protocol['script_sha256'],'S2-B script SHA does not match run protocol')
        ok('s2b_script', {'path':str(script),'sha256':actual_script_sha})
    else:
        report['notes'].append('S2-B script file not found at default/selected path; run-time SHA remains recorded in protocol but cannot be independently rechecked.')

    s2a=Path(protocol['input_dir']).resolve()
    s2a_summary=json.loads((s2a/'summary.json').read_text())
    need(s2a_summary.get('status')=='PASS' and s2a_summary.get('stage')=='S2-A','S2-A summary not PASS')
    need(s2a_summary.get('artifacts')==EXPECTED_S2A,'S2-A manifest hashes differ from accepted protocol')
    for name,digest in EXPECTED_S2A.items():
        need(sha(s2a/name)==digest, f'S2-A artifact hash mismatch: {name}')
    for k,v in EXPECTED_SUMMARY.items():
        need(s2a_summary.get(k)==v, f'S2-A summary mismatch {k}: {s2a_summary.get(k)} != {v}')
    ok('s2a_input_integrity', {'input_dir':str(s2a),'artifact_hashes':'4/4 exact','frames':361,'paired_frames':353,'raw_del':435358})

    for name,digest in summary['artifacts'].items():
        p=out/name
        need(p.is_file(),f'missing S2-B artifact {name}')
        need(sha(p)==digest,f'S2-B artifact hash mismatch {name}')
    ok('s2b_artifact_hashes', {'verified':len(summary['artifacts']),'artifacts':summary['artifacts']})

    frames=json.loads((s2a/'effective_frames.json').read_text())
    a=npz(s2a/'f4_inputs.npz'); d=npz(s2a/'del_index.npz')
    g=npz(out/'frozen_train_oof_gates.npz')
    fc=npz(out/'train_frame_counts.npz')
    fm=npz(out/'f4_new_masks.npz')
    da=npz(out/'del_action_mask.npz')
    n=len(a['features_127'])
    need(n==85170 and len(frames)==361,'S2-A row/frame count mismatch')
    # Independently verify row-to-frame identities in both S2-A row tables.
    for table_name,table in [('F4 inputs',a),('DEL index',d)]:
        ix=table['frame_index'].astype(int)
        need((ix>=0).all() and (ix<len(frames)).all(),f'{table_name}: frame index out of bounds')
        need(np.array_equal(table['scene_token'].astype(str),np.asarray([frames[j]['scene'] for j in ix])),f'{table_name}: scene/frame identity mismatch')
        need(np.array_equal(table['sample_idx'].astype(str),np.asarray([frames[j]['sample_idx'] for j in ix])),f'{table_name}: sample/frame identity mismatch')
        need(np.array_equal(table['fold_id'],np.asarray([frames[j]['fold_id'] for j in ix])),f'{table_name}: fold/frame identity mismatch')
    need(g['row_index'].shape==(n,) and np.array_equal(g['row_index'],np.arange(n)),'OOF row_index is not complete canonical order')
    need(g['fold_id'].shape==(n,) and np.array_equal(g['fold_id'],a['fold_id']),'OOF fold ids differ from S2-A rows')
    for k in KEYS:
        need(np.array_equal(g[k],a[k]),f'OOF identity mismatch: {k}')
    need(len(set(zip(g['scene_token'].astype(str),g['sample_idx'].astype(str),g['horizon'].astype(int),g['patch_r'].astype(int),g['patch_c'].astype(int))))==n,'duplicate OOF patch identity')
    for k in ('v2_mag','v2_sign_prob','attenuation_probability','readmission_score'):
        need(g[k].shape==(n,) and np.isfinite(g[k]).all(),f'OOF prediction invalid: {k}')
    for k in ('V2_HARD','E1','F3','F4'):
        need(g[k].shape==(n,) and np.isin(g[k],np.array([0,.1,1],np.float32)).all(),f'OOF gate invalid: {k}')
        hist={str(float(v)):int((g[k]==v).sum()) for v in np.array([0,.1,1],np.float32)}
        need(hist==summary['gate_histogram'][k],f'gate histogram mismatch: {k}')
    row_fold_counts={int(i):int((g['fold_id']==i).sum()) for i in range(5)}
    need(row_fold_counts==EXPECTED_ROW_FOLDS,f'OOF row fold counts mismatch: {row_fold_counts}')
    accept=g['V2_HARD'].astype(bool)
    need(np.array_equal(g['E1']>0,accept),'E1 changed the accepted/rejected support')
    need(np.all(g['F3'][accept]==1) and np.all(g['F4'][accept]==g['E1'][accept]),'F3/F4 accepted-row gate policy mismatch')
    need(np.all(g['F3'][~accept]<=.1) and np.all(g['F4'][~accept]<=.1),'F3/F4 rejected-row gate policy mismatch')
    for i in range(5):
        rows=np.flatnonzero(g['fold_id']==i)
        rejected=int((~accept[rows]).sum())
        expected_readmit=int(np.floor(.2*rejected))
        actual_readmit=int(((~accept[rows])&(g['F4'][rows]==np.float32(.1))).sum())
        need(actual_readmit==expected_readmit,f'fold {i}: F4 readmission count differs from fixed top-20% policy')
    ok('oof_row_identity_and_values', {'rows':n,'fold_rows':row_fold_counts,'gates':'finite and in {0,0.1,1}','fixed_readmission_policy':'top floor(20% rejected) per outer fold'})

    # Validate every inner pair prediction and reconstruct the inner-OOF features used by each outer model.
    pair_pred={}; checkpoint_hashes={}
    for i in range(5):
        for j in range(i+1,5):
            folder=out/f'inner_exclude_{i}_{j}'
            need((folder/'v2.pth').is_file(),'missing inner V2 checkpoint '+str(folder))
            checkpoint_hashes[f'inner_exclude_{i}_{j}/v2.pth']=sha(folder/'v2.pth')
            z=npz(folder/'prediction.npz')
            expected=np.flatnonzero(np.isin(a['fold_id'],[i,j]))
            need(np.array_equal(z['row_index'],expected),f'inner pair {i},{j}: prediction row coverage mismatch')
            need(np.array_equal(z['fold_id'],a['fold_id'][expected]),f'inner pair {i},{j}: fold ids mismatch')
            need(z['extra'].shape==(len(expected),2) and np.isfinite(z['extra']).all(),f'inner pair {i},{j}: invalid predictions')
            pair_pred[i,j]={int(r):v for r,v in zip(z['row_index'],z['extra'])}
    ok('inner_nested_oof_coverage', {'pair_fits':10,'all_pair_predictions_complete':True})

    outer_reports=[]; covered=[]
    for i in range(5):
        folder=out/f'outer_{i}'
        for fn in ('v2.pth','e1.pth','f3.joblib','inner_fit_features.npz','hold_predictions.npz','summary.json'):
            need((folder/fn).is_file(),f'outer fold {i}: missing {fn}')
        for fn in ('v2.pth','e1.pth','f3.joblib'):
            checkpoint_hashes[f'outer_{i}/{fn}']=sha(folder/fn)
        fit_idx=np.flatnonzero(a['fold_id']!=i); hold_idx=np.flatnonzero(a['fold_id']==i)
        inner=npz(folder/'inner_fit_features.npz'); hold=npz(folder/'hold_predictions.npz')
        need(np.array_equal(inner['row_index'],fit_idx),f'outer {i}: inner-fit rows mismatch')
        need(np.array_equal(inner['fold_id'],a['fold_id'][fit_idx]),f'outer {i}: inner-fit fold IDs mismatch')
        need(inner['extra'].shape==(len(fit_idx),2) and np.isfinite(inner['extra']).all(),f'outer {i}: inner-fit features invalid')
        reconstructed=np.asarray([pair_pred[tuple(sorted((i,int(a['fold_id'][r]))))][int(r)] for r in fit_idx],np.float32)
        need(np.array_equal(inner['extra'],reconstructed),f'outer {i}: nested inner predictions do not match pair files')
        need(np.array_equal(hold['row_index'],hold_idx),f'outer {i}: hold rows mismatch')
        need(np.all(a['fold_id'][hold['row_index']]==i),f'outer {i}: hold fold IDs mismatch')
        need(hold['extra'].shape==(len(hold_idx),2) and np.isfinite(hold['extra']).all(),f'outer {i}: hold V2 predictions invalid')
        comparisons=[('extra',hold['extra'][:,0],g['v2_mag'][hold_idx]),('extra-sign',hold['extra'][:,1],g['v2_sign_prob'][hold_idx]),('attenuation_probability',hold['attenuation_probability'],g['attenuation_probability'][hold_idx]),('readmission_score',hold['readmission_score'],g['readmission_score'][hold_idx])]
        for k,x,y in comparisons:
            need(np.array_equal(x,y),f'outer {i}: frozen OOF mismatch {k}')
        for k in ('V2_HARD','E1','F3','F4'):
            need(np.array_equal(hold[k],g[k][hold_idx]),f'outer {i}: frozen gate mismatch {k}')
        sr=json.loads((folder/'summary.json').read_text())
        need(sr['fold']==i and sr['fit_rows']==len(fit_idx) and sr['hold_rows']==len(hold_idx),f'outer {i}: summary row counts mismatch')
        need(sr['fit_accepted']==int((inner['extra'][:,0]>0).sum()),f'outer {i}: fit accepted count mismatch')
        need(sr['hold_accepted']==int((hold['extra'][:,0]>0).sum()),f'outer {i}: hold accepted count mismatch')
        need(sr['hold_attenuated']==int(((hold['extra'][:,0]>0)&(hold['attenuation_probability']>.5)).sum()),f'outer {i}: hold attenuation count mismatch')
        need(sr['hold_readmitted']==int(((hold['extra'][:,0]<=0)&(hold['F4']==np.float32(.1))).sum()),f'outer {i}: hold readmission count mismatch')
        fit_scenes=sorted(set(a['scene_token'][fit_idx].astype(str)))
        hold_scenes=list(FOLDS[i])
        need(sr['fit_scenes']==fit_scenes and sr['hold_scenes']==hold_scenes,f'outer {i}: scene split mismatch')
        need(not set(sr['fit_scenes']) & set(sr['hold_scenes']),f'outer {i}: scene leakage')
        covered.extend(hold_idx.tolist())
        outer_reports.append({'fold':i,'fit_rows':len(fit_idx),'hold_rows':len(hold_idx),'hold_scenes':hold_scenes})
    need(sorted(covered)==list(range(n)),'outer holdouts do not partition all OOF rows exactly once')
    need(summary.get('inner_v2_fits')==10 and summary.get('outer_v2_fits')==5 and summary.get('e1_fits')==5 and summary.get('f3_fits')==5,'fit counts differ from expected')
    summary_folds=summary.get('folds',[])
    need(len(summary_folds)==5,'summary fold report count mismatch')
    for i,sr in enumerate(summary_folds):
        need(sr['fold']==i and sr['fit_rows']==outer_reports[i]['fit_rows'] and sr['hold_rows']==outer_reports[i]['hold_rows'] and sr['hold_scenes']==outer_reports[i]['hold_scenes'],f'summary fold {i} differs from saved outer fold')
    ok('outer_nested_oof_and_model_artifacts', {'outer_folds':outer_reports,'outer_holdout_partition':'exactly once','inner_predictions_reconstructed':True})
    ok('model_checkpoint_inventory', {'checkpoint_files':len(checkpoint_hashes),'sha256':checkpoint_hashes})

    # Check DEL action domain against S2-A source arrays.
    need(da['action_mask'].shape==(64252,16) and da['loss_mask'].shape==(64252,16) and da['target_delete'].shape==(64252,16),'DEL action array shape mismatch')
    for k in KEYS+('frame_index','fold_id'):
        need(np.array_equal(da[k],d[k]),f'DEL action identity differs from S2-A: {k}')
    need(np.array_equal(da['action_mask'],d['candidate_del'].astype(bool)),'DEL action mask does not equal full raw candidate domain')
    need(np.array_equal(da['loss_mask'],d['loss_mask'].astype(bool)),'DEL loss mask differs from S2-A')
    need(np.array_equal(da['target_delete'],d['target_delete'].astype(bool)),'DEL labels differ from S2-A')
    need(int(da['action_mask'].sum())==435358 and int(da['loss_mask'].sum())==435358,'DEL action/supervision count mismatch')
    need(int((da['loss_mask'] & da['target_delete']).sum())==264007 and int((da['loss_mask'] & ~da['target_delete']).sum())==171351,'DEL positive/negative label count mismatch')
    paired=np.asarray([bool(r['paired_present']) for r in frames])
    need(not (~paired[da['frame_index']]).any(),'DEL action rows include missing paired-feature frames')
    dd=summary['del_domain']
    for k,v in {'frames':361,'raw_del':435358,'action_del':435358,'supervised_del':435358,'missing_del':0,'raw_add':580316}.items():
        need(dd.get(k)==v,f'DEL domain summary mismatch {k}')
    need(dd.get('action_matches_s2a') is True and dd.get('ego_preservation_verified') is True,'DEL domain closure flags are not true')
    ok('del_action_domain', {'patch_rows':64252,'action_cells':int(da['action_mask'].sum()),'positive_delete':int(da['target_delete'].sum()),'negative_keep':int((da['loss_mask'] & ~da['target_delete']).sum()),'missing_feature_del':0})

    # Recompute the complete F4 replay and all per-frame counts from the frozen OOF gates.
    need(fc['counts'].shape==(361,6,2,3),'frame count tensor shape mismatch')
    need(np.array_equal(fc['methods'].astype(str),np.asarray(METHODS)),'method order mismatch')
    need(np.array_equal(fc['regions'].astype(str),np.asarray(list(REGIONS))),'region order mismatch')
    need(np.array_equal(fc['scene_token'].astype(str),np.asarray([r['scene'] for r in frames])),'frame scene order mismatch')
    need(np.array_equal(fc['sample_idx'].astype(str),np.asarray([r['sample_idx'] for r in frames])),'frame sample order mismatch')
    need(np.array_equal(fc['fold_id'],np.asarray([r['fold_id'] for r in frames])),'frame fold order mismatch')
    need(fm['F4'].shape==(361,5,200,200) and np.isin(fm['F4'],[0,1]).all(),'F4 mask shape/binary mismatch')
    for k in ('scene_token','sample_idx','fold_id'):
        need(np.array_equal(fm[k],fc[k]),f'F4 mask frame identity mismatch: {k}')
    recomputed=np.zeros_like(fc['counts'])
    raw_del_total=raw_add_total=0
    a_groups=defaultdict(list); d_groups=defaultdict(list)
    for ix,j in enumerate(a['frame_index']): a_groups[int(j)].append(ix)
    for ix,j in enumerate(d['frame_index']): d_groups[int(j)].append(ix)
    for j,r in enumerate(frames):
        pth=root/r['probability']
        need(pth.is_file(),f'missing probability cache: {pth}')
        if 'probability_sha256' in r:
            need(sha(pth)==r['probability_sha256'],f'probability SHA mismatch: {pth}')
        with np.load(pth,allow_pickle=False) as z:
            pv=z['Pv']; pi=z['Pi_aligned']; ov=z['Ov'].astype(bool); oi=z['Oi'].astype(bool); official=z['Oofficial'].astype(bool)
            raw=z['GT']; gt=raw==1; warp=z['warp_valid_mask'].astype(bool)
            valid=z['gt_cell_valid_mask'].astype(bool)&z['future_valid_mask'].astype(bool)[:,None,None]&np.isin(raw,[0,1])
            need(pv.shape==pi.shape==ov.shape==oi.shape==official.shape==gt.shape==valid.shape==(5,200,200),'probability/GT tensor shape mismatch')
            need(valid.all(),'non-full valid mask found in replay')
            need(abs(float(z['test_seg_thresh'].item())-.1)<1e-8,'segmentation threshold mismatch')
            need(np.array_equal(ov,pv>THR) and np.array_equal(oi,pi>THR),'binary probability consistency mismatch')
            add=(~ov)&oi&warp[None]; delete=ov&(~oi)&warp[None]
            raw_add_total+=int(add.sum()); raw_del_total+=int(delete.sum())
            ai=np.asarray(a_groups.get(j,[]),dtype=np.int64); di=np.asarray(d_groups.get(j,[]),dtype=np.int64)
            axy=np.column_stack([a[k][ai] for k in ('horizon','patch_r','patch_c')]).astype(np.int64) if len(ai) else np.empty((0,3),np.int64)
            dxy=np.column_stack([d[k][di] for k in ('horizon','patch_r','patch_c')]).astype(np.int64) if len(di) else np.empty((0,3),np.int64)
            # ADD P4 anchor coverage must be exact.
            cover=np.zeros((5,50,50),bool)
            if len(axy): cover[axy[:,0],axy[:,1],axy[:,2]]=True
            add_anchor=add.reshape(5,50,4,50,4).any(axis=(2,4))
            need(np.array_equal(cover,add_anchor),f'ADD anchor coverage mismatch frame {j}')
            # Full raw DEL candidate patch rows must reconstruct every DEL cell exactly.
            del_patches=gather(delete,dxy)
            need(np.array_equal(del_patches,d['candidate_del'][di].astype(bool)),f'DEL candidate patch coverage mismatch frame {j}')
            need(np.array_equal(del_patches,da['action_mask'][di]),f'DEL action replay mismatch frame {j}')
            if len(di): need(bool(paired[j]),f'unpaired frame has DEL rows: {j}')
            delta=np.maximum(pi-pv,np.float32(0))*warp[None]
            row_gates={k:g[k][ai] for k in ('V2_HARD','E1','F3','F4')}
            preds={'Ego':ov,'Official_OR':official}
            for name,values in row_gates.items():
                grid=np.zeros((5,50,50),np.float32)
                if len(axy): grid[axy[:,0],axy[:,1],axy[:,2]]=values
                gate=np.repeat(np.repeat(grid,4,axis=1),4,axis=2)
                pred=(pv+gate*delta)>THR
                need(not (ov&~pred).any(),f'{name}: ego occupancy was removed at frame {j}')
                need(not ((pred&~ov)&~add).any(),f'{name}: occupancy added outside ADD at frame {j}')
                preds[name]=pred
            need(np.array_equal(preds['F4'].astype(np.uint8),fm['F4'][j]),f'F4 full-mask replay mismatch frame {j}')
            for m,name in enumerate(METHODS):
                for q,(lo,hi) in enumerate(REGIONS.values()):
                    sl=(slice(None),slice(lo,hi),slice(lo,hi))
                    pp=preds[name][sl]; gg=gt[sl]; vv=valid[sl]
                    recomputed[j,m,q]=np.asarray([(pp&gg&vv).sum(),(pp&~gg&vv).sum(),(~pp&gg&vv).sum()],np.int64)
    need(raw_del_total==435358 and raw_add_total==580316,'raw ADD/DEL totals mismatch')
    need(np.array_equal(recomputed,fc['counts']),'per-frame TP/FP/FN does not reproduce saved count tensor')
    ok('full_probability_replay', {'frames':361,'raw_add':raw_add_total,'raw_del':raw_del_total,'f4_mask_exact':True,'per_frame_counts_exact':True})

    # Recompute summary, per-fold and per-scene metrics from per-frame counts.
    allrows=np.arange(361)
    expected_all=aggregate_counts(recomputed,allrows)
    compare_metric_tree(summary['metrics'],expected_all,'summary metrics')
    by_fold=json.loads((out/'metrics_by_fold.json').read_text())
    by_scene=json.loads((out/'metrics_by_scene.json').read_text())
    for i in range(5):
        rows=np.flatnonzero(fc['fold_id']==i)
        need(len(rows)==EXPECTED_FRAME_FOLDS[i],f'fold {i} frame count mismatch')
        compare_metric_tree(by_fold[str(i)],aggregate_counts(recomputed,rows),f'fold {i} metrics')
    for scene in sorted(FOLD_OF):
        rows=np.flatnonzero(fc['scene_token'].astype(str)==scene)
        need(len(rows)>0,f'no frames for scene {scene}')
        compare_metric_tree(by_scene[scene],aggregate_counts(recomputed,rows),f'scene {scene} metrics')
    ok('metrics_recomputed', {'summary':'exact within 1e-10','fold_tables':5,'scene_tables':len(FOLD_OF)})

    report['status']='PASS'
    report['conclusion']='S2-B saved artifacts, nested OOF provenance, full DEL action domain, F4 masks, and per-frame metrics passed read-only audit.'
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('/root/autodl-tmp/UniV2x'))
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--historical',type=Path,default=None)
    ap.add_argument('--script',type=Path,default=None)
    args=ap.parse_args()
    try:
        run(args)
    except Exception as e:
        print(json.dumps({'status':'FAIL','error':repr(e)},indent=2,ensure_ascii=False))
        sys.exit(1)
