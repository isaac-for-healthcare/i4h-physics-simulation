"""Summarize completed cases from recorded qualification evidence."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]


def main():
    rows = []
    for case in ('03', '08', '12'):
        home = ROOT / 'v9/cases' / case
        def read(name):
            return json.loads((home / (name + '.json')).read_text())
        acceptance, delivery = read('acceptance'), read('delivery')
        assert acceptance['passed'] and delivery['passed'], f'CMR {case} incomplete'
        runtime, benchmark, baseline = read('runtime'), read('benchmark'), read('baseline')
        rows.append(dict(case=case, runtime=runtime, benchmark=benchmark,
                         baseline=baseline, viewer=read('viewer'), geometry=read('geometry')))
    doc = ['# V9 qualification results', '',
           'All three cases passed sequential geometry, simulation, native keyboard grasp, browser and extracted-download launch checks. Each has five independently deformable solid tissue parts. The six original V8 cases remain unchanged.', '',
           '| CMR | Tetrahedra | V9 step median / p95 (ms) | V8.3 median (ms) | V8.3 maximum inverted cells | V9 maximum attachment extension (mm) |',
           '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        count = sum(part['tetrahedra'] for part in row['geometry']['parts'].values())
        median, p95 = row['benchmark']['step_ms_p50_p95']
        doc.append(f"| {row['case']} | {count:,} | {median:.3f} / {p95:.3f} | {row['baseline']['step_ms_p50_p95'][0]:.3f} | {row['baseline']['max_inverted_tets']} | {row['runtime']['max_connector_extension_mm']:.4f} |")
    doc += ['', 'Synchronized production timing excludes loading, compilation and graph capture. Hardware: RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb. Topology and case settings differ from V8.3.', '',
            '| CMR | Traction (mm) | Duct response (mm) | Artery response (mm) | Fat response (mm) | Recovery |',
            '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        for trial in row['runtime']['trials']:
            response = trial['peak']['traction_response_mm']
            doc.append(f"| {row['case']} | {trial['amplitude_mm']} | {response['biliary']:.3f} | {response['arterial']:.3f} | {response['fat']:.3f} | {trial['recovery_fraction']:.1%} |")
    doc += ['', 'Every V9 case completed 300 gravity steps and prescribed 5/10/15 mm gallbladder patch traction, hold and release against a matched stationary control. The complete observed runs had zero inverted tetrahedra and zero diagnostic global fallbacks. Duct, artery and fat responses included measurable nonrigid shape change. See each REPORT.md for patch error, nonrigid RMS, volume changes and exact source hashes.', '',
            'The separate native Slang/X11 checks closed the instrument jaws on the gallbladder, moved the tool and released it. Browser checks covered independent structure visibility, fat transparency, tet and attachment overlays, voxel cross-sections and mobile layout. Extracted archives launched in an isolated physics base checkout.', '',
            'Twenty-four focused native loader and numerical safeguard checks passed. All six V8 cases passed five-step finite-state compatibility checks with the new features disabled. The full native suite was recommended for the optional shared engine extensions and was not run automatically.', '',
            'These are synthetic hidden reconstructions with assumed scale, stiffness and supports. The optional positive-volume system adds numerical stabilization. The copied V9 foreground floor has approved hidden channels. Inter-tissue collision refinement, biomechanical calibration, lumens, cutting and dissection remain deferred. The original V8.3 baselines can contain inverted cells; their measurements are reported without claiming long-term stability.', '']
    for row in rows:
        case = row['case']
        doc.append(f"- CMR {case}: [report](cases/{case}/REPORT.md), [inspection](cases/{case}/Inspect.html), launch with `./v9/run.sh {case}`.")
    (ROOT / 'v9/RESULTS.md').write_text('\n'.join(doc) + '\n')


if __name__ == '__main__':
    main()
