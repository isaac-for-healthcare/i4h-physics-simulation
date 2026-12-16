"""Describe observed qualification results without promoting incomplete cases."""
from common import *
from qualification_context import valid as context_valid

def read(name):
    p=HOME/name
    return json.loads(p.read_text()) if p.exists() else None

def main():
    geometry=read('geometry.json');runtime=read('runtime.json');baseline=read('baseline.json');viewer=read('viewer.json');benchmark=read('benchmark.json')
    current=sha(OUT/'bundle-manifest.json') if (OUT/'bundle-manifest.json').exists() else None
    numerical=bool(runtime and runtime['accepted'] and runtime.get('case_yaml_sha256')==sha(SCENE) and runtime.get('bundle_manifest_sha256')==current)
    viewer_valid=bool(viewer and viewer['passed'] and viewer.get('case_yaml_sha256')==sha(SCENE) and viewer.get('bundle_manifest_sha256')==current)
    independent=read('independent-geometry.json');silhouette=read('silhouette.json')
    geometry_valid=all(record and record.get('passed') and record.get('case_yaml_sha256')==sha(SCENE) and record.get('bundle_manifest_sha256')==current for record in (independent,silhouette))
    baseline_valid=bool(baseline and baseline.get('case')==CASE and baseline.get('baseline') and baseline.get('gravity_steps')==300 and baseline.get('finite') and len(baseline.get('step_ms_p50_p95',[]))==2)
    context_matches=context_valid()
    complete=numerical and viewer_valid and geometry_valid and context_matches and baseline_valid
    doc=[f'# CMR {CASE} V9 qualification', '',f'Acceptance: **{"passed" if complete else "NOT PASSED / incomplete"}**.','',
         'This is a synthetic solid reconstruction. Hidden branches, scale, stiffness, support and attachments are modelling assumptions. No patient-specific anatomy or tissue-force validation is claimed.','']
    if geometry:
        doc+=['## Rest geometry','','| Part | Particles | Tetrahedra | Minimum float32 rest volume (mm³) |','|---|---:|---:|---:|']
        for name,stats in geometry['parts'].items():doc.append(f"| {name} | {stats['particles']:,} | {stats['tetrahedra']:,} | {stats['min_volume_mm3']:.6g} |")
        doc+=['', 'The exporter checks all tissue pairs and both fixed surrounding surfaces. The bundle carries separate part-local nodes and explicit barycentric mechanical attachments. Full values and source hashes are in `geometry.json`.','']
    if geometry and geometry.get('support'):
        doc+=['The liver retains its posterior support and has an additional soft hilar support sphere. Other tissues have no direct pins. Arterial root springs represent omitted proximal connective tissue. These support choices are explicit modelling assumptions.','']
    if runtime:
        limiter=runtime.get('numerical_limiter',{})
        doc += ['The optional positive-volume guard repairs near-collapsed cells on movable nodes, then backtracks local corrections. It adds numerical stabilization, not a tissue force law. Global fallback events: '+str(limiter.get('fallbacks'))+'; peak per-frame average fraction of node events limited per sweep: '+str(limiter.get('peak_limited_fraction_per_sweep'))+'.','']
        doc+=['## Simulation','',f"Observed {runtime['gravity_steps']} gravity steps on {runtime['device']}, CUDA graph = {runtime['cuda_graph']}. Each observed step is checked for finite state and signed volume. Frames are retained every ten steps.",'',
              f"Maximum inverted cells: **{runtime['max_inverted_tets']}**; minimum volume/rest-volume ratio: {runtime['minimum_volume_ratio']:.6g}; maximum connector extension: {runtime['max_connector_extension_mm']:.4f} mm.",'',
              f"Rest volume constraints below the configured cutoff: {runtime['volume_cutoff']['rest_constraints_below_cutoff']}. Median/p95 synchronized physics step: {runtime['step_ms_p50_p95'][0]:.3f}/{runtime['step_ms_p50_p95'][1]:.3f} ms. Compilation and capture are excluded.",'',
              '| Traction (mm) | Duct response (mm) | Artery response (mm) | Fat response (mm) | Recovery |','|---:|---:|---:|---:|---:|']
        for trial in runtime['trials']:
            r=trial['peak']['traction_response_mm']
            doc.append(f"| {trial['amplitude_mm']} | {r['biliary']:.4f} | {r['arterial']:.4f} | {r['fat']:.4f} | {100*trial['recovery_fraction']:.1f}% |")
        if runtime['trials']:
            doc+=['','| Traction (mm) | Duct nonrigid node RMS (mm) | Artery RMS (mm) | Fat RMS (mm) | Patch error (mm) |','|---:|---:|---:|---:|---:|']
            for trial in runtime['trials']:
                d=trial['peak']['deformation_rms_mm']
                doc.append(f"| {trial['amplitude_mm']} | {d['biliary']:.4f} | {d['arterial']:.4f} | {d['fat']:.4f} | {trial['patch_target_error_mm']:.5f} |")
            doc+=['','Nonrigid node RMS removes the best rigid alignment to the matched control. It measures shape change, not calibrated tissue strain.','']
        doc+=['',f"Patch: {runtime.get('traction_patch_selection','see runtime metadata')}; direction: {runtime.get('traction_direction_world')}.",'', 'Traction prescribes a 4 mm radius gallbladder patch over 450 steps, holds for 60 steps and releases for 180 steps. Response and recovery are measured against a matched zero-displacement hold and release from the same gravity endpoint coordinates, starting at zero velocity. This is distinct from instrument grasping.','']
    else:doc+=['## Simulation','','Pending qualification. Rest geometry does not establish runtime stability.','']
    if runtime and (HOME/'runtime-metrics.json').exists():
        sampled=json.loads((HOME/'runtime-metrics.json').read_text())
        if sampled:
            doc+=['## Sampled total part volume','','Samples every ten steps; ratios are total part volume divided by rest volume.','','| Part | Minimum sampled ratio | Maximum sampled ratio |','|---|---:|---:|']
            for name in runtime['parts']:
                values=[row['volume_ratio_by_part'][name] for row in sampled]
                doc.append(f"| {name} | {min(values):.5f} | {max(values):.5f} |")
            doc+=['']
    if runtime and runtime.get('end_gravity_speed_mm_s_p50_p95_max'):
        doc += ['End-of-gravity particle speed p50/p95/max (mm/s): '+str(runtime['end_gravity_speed_mm_s_p50_p95_max'])+'. The 300-step endpoint is not a claim of static equilibrium.','']
    if benchmark and benchmark.get('case_yaml_sha256')==sha(SCENE) and benchmark.get('bundle_manifest_sha256')==current:
        timing=benchmark['step_ms_p50_p95']
        doc += [f"Production case without the validation patch: median/p95 {timing[0]:.3f}/{timing[1]:.3f} ms over {benchmark['steps']} isolated synchronized frames. Compilation and graph capture are excluded.",'']
    if baseline:
        doc+=['## V8.3 comparison','',f"Unchanged V8.3 case: {baseline['gravity_steps']} gravity steps, {baseline['max_inverted_tets']} maximum inverted cells, {baseline['step_ms_p50_p95'][0]:.3f} ms median and {baseline['step_ms_p50_p95'][1]:.3f} ms p95, on {baseline['device']}. Runs use isolated GPU timing; case settings and topology differ.",'']
    doc+=['## Standalone viewer','',json.dumps(viewer,indent=2) if viewer else 'Pending keyboard grasp, motion and release qualification.','',
          '## Known limits','','Inter-tissue collision refinement, lumens, dissection and cutting are deferred. The fixed foreground fat is a V9 copy with hidden channels carved around the trees, as approved; the enclosing cavity is copied from V8.3. The six V8 cases remain unchanged. Small rest clearances and compliant attachments do not establish collision-free dynamics. Hidden channels in the copied floor provide initial clearance for the reconstructed trees.','',
          'See `APPROVED_PLAN.md` in the V9 root for the required sequential acceptance gates. Earlier failed experiments are retained locally for diagnosis.','',
          'Includes modified BodyParts3D liver geometry, © The Database Center for Life Science, CC BY 4.0.']
    (HOME/'REPORT.md').write_text('\n'.join(doc)+'\n')
    save_json(HOME/'acceptance.json',dict(case=CASE,passed=complete,numerical=numerical,viewer=viewer_valid,geometry=geometry_valid,context=context_matches,baseline=baseline_valid,bundle_manifest_sha256=current))
if __name__=='__main__':main()
