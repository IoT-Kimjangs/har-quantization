"""Evaluate the WISDM models on team smartphone accelerometer recordings (offline).

Input: CSV files exported from a recording app (e.g. phyphox "Acceleration with g"),
named P<number>_<activity>_<run>.csv, e.g. P1_walking_01.csv. Only time and X/Y/Z
acceleration are read; every other column is ignored and nothing raw is written out.
Only aggregate metrics are saved (metrics.json). Per-window predictions are not written,
because with participant/activity/run they would form a per-person activity record.

Processing follows docs/extension-plan.md:
- drop the first and last 5 s of each file
- split the recording where two samples are more than 0.5 s apart
- resample each part to 20 Hz (50 ms) with linear interpolation
- convert m/s^2 to the WISDM scale (10 = 1 g = 9.81 m/s^2)
- cut 80-step windows with step 40 inside each part, standardize with the WISDM scaler
Metrics are reported only for the activities that were actually recorded.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
ACTIVITY_FILE_NAMES = {'downstairs': 'Downstairs', 'jogging': 'Jogging', 'sitting': 'Sitting',
                       'standing': 'Standing', 'upstairs': 'Upstairs', 'walking': 'Walking'}
FILE_PATTERN = re.compile(r'^(P\d+)_([a-z]+)_(\d+)\.csv$')
TRIM_S, MAX_GAP_S, STEP_S, G = 5.0, 0.5, 0.05, 9.81
VARIANTS = ('keras', 'tflite_fp32', 'tflite_fp16', 'tflite_int8_dynamic', 'tflite_int8_full')


def digest(path):
    import hashlib
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_recording(path):
    """Return time (s) and x, y, z (m/s^2) from an exported CSV, ignoring other columns."""
    import numpy as np
    text = path.read_text(encoding='utf-8-sig', errors='replace')
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=',;\t')
    rows = list(csv.reader(text.splitlines(), dialect))
    header = [h.strip().strip('"') for h in rows[0]]
    if any('linear' in h.lower() for h in header):
        raise ValueError(f'{path.name}: 중력을 뺀 선형 가속도입니다. 중력 포함 가속도로 다시 내보내 주세요.')
    find = lambda pattern: next((i for i, h in enumerate(header) if re.search(pattern, h, re.I)), None)
    cols = [find(r'^time'), find(r'acceleration\s*x|^x\b|accel.*x'), find(r'acceleration\s*y|^y\b|accel.*y'),
            find(r'acceleration\s*z|^z\b|accel.*z')]
    if None in cols:
        raise ValueError(f'{path.name}: 시간·X·Y·Z 열을 찾지 못했습니다. 머리글: {header}')
    values = []
    for row in rows[1:]:
        try:
            values.append([float(row[i].replace(',', '.') if dialect.delimiter != ',' else row[i]) for i in cols])
        except (ValueError, IndexError):
            continue
    data = np.array(values, dtype=np.float64)
    data = data[np.isfinite(data).all(axis=1)]
    data = data[np.argsort(data[:, 0], kind='stable')]
    return data[:, 0], data[:, 1:4]


def windows_from_recording(t, xyz, length, step):
    """Trim, split at gaps, resample to 20 Hz, rescale, and cut windows. Returns windows and stats."""
    import numpy as np
    keep = (t >= t[0] + TRIM_S) & (t <= t[-1] - TRIM_S)
    t, xyz = t[keep], xyz[keep]
    stats = {'raw_samples_after_trim': int(len(t)), 'parts': 0, 'parts_too_short': 0,
             'median_raw_interval_ms': float(np.median(np.diff(t)) * 1000) if len(t) > 1 else None}
    out = []
    if len(t) < 2:
        return out, stats
    breaks = np.where(np.diff(t) > MAX_GAP_S)[0] + 1
    for part in np.split(np.arange(len(t)), breaks):
        pt, pv = t[part], xyz[part]
        grid = np.arange(pt[0], pt[-1] + 1e-9, STEP_S)
        if len(grid) < length:
            stats['parts_too_short'] += 1
            continue
        stats['parts'] += 1
        resampled = np.stack([np.interp(grid, pt, pv[:, k]) for k in range(3)], axis=1) * (10.0 / G)
        for start in range(0, len(grid) - length + 1, step):
            out.append(resampled[start:start + length])
    return out, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, default=Path('data/raw/phone'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--quant-result', type=Path, default=Path('results/2026-11-10-macos-wisdm-quantization'))
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        raise ValueError('프로젝트 가상환경의 Python으로 실행해주세요.')
    resolve = lambda p: p if p.is_absolute() else ROOT / p
    source, output, quant_dir = resolve(args.input), resolve(args.output), resolve(args.quant_result)
    if output.exists() and any(output.iterdir()):
        raise ValueError('기존 결과를 덮어쓰지 않습니다. 다른 --output 경로를 지정해주세요.')
    files = sorted(p for p in source.glob('*.csv'))
    if not files:
        raise ValueError(f'{source}에 CSV가 없습니다.')
    bad = [p.name for p in files if not FILE_PATTERN.match(p.name) or FILE_PATTERN.match(p.name)[2] not in ACTIVITY_FILE_NAMES]
    if bad:
        raise ValueError(f'파일 이름 규칙(P1_walking_01.csv)과 다릅니다: {bad}')

    os.environ.setdefault('KERAS_BACKEND', 'tensorflow')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score
    prep_config = json.loads((ROOT / 'configs/wisdm-preprocessing.json').read_text(encoding='utf-8'))
    labels = json.loads((ROOT / 'configs/wisdm-data.json').read_text(encoding='utf-8'))['label_order']
    length, step = prep_config['window_length'], prep_config['window_step']
    scaler = json.loads((ROOT / prep_config['output_directory'] / 'scaler.json').read_text(encoding='utf-8'))
    mean, scale = np.array(scaler['mean']), np.array(scaler['scale'])

    windows, meta, file_stats = [], [], []
    for path in files:
        participant, activity, run = FILE_PATTERN.match(path.name).groups()
        t, xyz = read_recording(path)
        ws, stats = windows_from_recording(t, xyz, length, step)
        label = labels.index(ACTIVITY_FILE_NAMES[activity])
        for i, w in enumerate(ws):
            windows.append(w)
            meta.append((participant, activity, run, i, label))
        magnitude = [float(np.linalg.norm(w, axis=1).mean() * G / 10) for w in ws]
        file_stats.append({'file': path.name, 'participant': participant, 'activity': activity, 'run': run,
                           'windows': len(ws), 'mean_magnitude_m_s2': float(np.mean(magnitude)) if magnitude else None,
                           **stats})
        print(f'{path.name}: 조각 {len(ws)}개', flush=True)
    if not windows:
        raise ValueError('만들어진 조각이 없습니다. 기록 길이(앞뒤 5초 제외 후 4초 이상)를 확인해주세요.')
    raw = np.stack(windows).astype(np.float32)
    inputs = ((raw - mean) / scale).astype(np.float32)
    truth = np.array([m[4] for m in meta])

    quant = json.loads((quant_dir / 'metrics.json').read_text(encoding='utf-8'))
    model_config = json.loads((ROOT / 'configs/wisdm-model.json').read_text(encoding='utf-8'))
    paths = {'keras': ROOT / model_config['local_path']}
    paths.update({f'tflite_{n}': ROOT / f'models/wisdm_transformer_{n}.tflite' for n in ('fp32', 'fp16', 'int8_dynamic', 'int8_full')})
    expected = {'keras': quant['source_keras_sha256'], 'tflite_fp32': quant['fp32_model_sha256']}
    expected.update({f'tflite_{n}': r['sha256'] for n, r in quant['variants'].items()})
    for name, path in paths.items():
        if digest(path) != expected[name]:
            raise ValueError(f'{name}: 모델 해시가 기록과 다릅니다.')

    predictions = {}
    sys.path.insert(0, str(ROOT / 'src'))
    import keras
    import tensorflow as tf
    from har_quantization.layers import AddPositionEmbedding
    tf.config.set_visible_devices([], 'GPU')
    model = keras.models.load_model(paths['keras'], custom_objects={'AddPositionEmbedding': AddPositionEmbedding},
                                    compile=False, safe_mode=True)
    predictions['keras'] = model.predict(inputs, batch_size=256, verbose=0).argmax(axis=1)
    from ai_edge_litert.interpreter import Interpreter
    for name in VARIANTS[1:]:
        interpreter = Interpreter(model_path=str(paths[name]), num_threads=1)
        interpreter.allocate_tensors()
        inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
        int8 = inp['dtype'] == np.int8
        in_scale, in_zero = inp['quantization']
        out_scale, out_zero = out['quantization']
        result = []
        for i in range(len(inputs)):
            x = inputs[i:i + 1]
            if int8:
                x = np.clip(np.rint(x / in_scale + in_zero), -128, 127).astype(np.int8)
            interpreter.set_tensor(inp['index'], x)
            interpreter.invoke()
            y = interpreter.get_tensor(out['index'])
            if int8:
                y = (y.astype(np.float32) - out_zero) * out_scale
            result.append(int(y.argmax()))
        predictions[name] = np.array(result)

    present = sorted(set(truth.tolist()))
    report = {
        'scope': 'Offline evaluation of team smartphone recordings. Metrics cover only the recorded activities.',
        'recorded_activities': [labels[i] for i in present],
        'not_recorded_activities': [l for i, l in enumerate(labels) if i not in present],
        'metric_note': f'{len(present)}개 행동 기준 지표. 수집하지 않은 행동으로 예측하면 오답으로 셈.',
        'processing': {'trim_seconds': TRIM_S, 'split_gap_seconds': MAX_GAP_S, 'resample_hz': 1 / STEP_S,
                       'interpolation': 'linear', 'unit_scale': '10 / 9.81 (m/s^2 to WISDM scale)',
                       'window_length': length, 'window_step': step, 'scaler': 'WISDM training scaler (unchanged)'},
        'windows': len(truth),
        'windows_by_activity': {labels[k]: v for k, v in sorted(Counter(truth.tolist()).items())},
        'windows_by_participant': dict(sorted(Counter(m[0] for m in meta).items())),
        'files': file_stats, 'models': {},
    }
    part = np.array([m[0] for m in meta])
    for name, pred in predictions.items():
        matrix = [[int(((truth == r) & (pred == c)).sum()) for c in range(len(labels))] for r in present]
        report['models'][name] = {
            'accuracy_percent': float(accuracy_score(truth, pred) * 100),
            'macro_f1_percent_recorded_activities': float(f1_score(truth, pred, labels=present, average='macro', zero_division=0) * 100),
            'per_activity_recall_percent': {labels[r]: float((pred[truth == r] == r).mean() * 100) for r in present},
            'confusion_rows_recorded_cols_all': {'rows': [labels[r] for r in present], 'cols': labels, 'matrix': matrix},
            'agreement_with_tflite_fp32_percent': float((pred == predictions['tflite_fp32']).mean() * 100),
            'correct_by_participant_activity': {
                p: {labels[r]: [int(((part == p) & (truth == r) & (pred == r)).sum()), int(((part == p) & (truth == r)).sum())]
                    for r in present if ((part == p) & (truth == r)).any()}
                for p in sorted(set(part.tolist()))},
        }
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for name, r in report['models'].items():
        print(f"{name}: 정확도 {r['accuracy_percent']:.2f}%, Macro-F1 {r['macro_f1_percent_recorded_activities']:.2f}%, "
              f"FP32와 일치 {r['agreement_with_tflite_fp32_percent']:.1f}%")


if __name__ == '__main__':
    main()
