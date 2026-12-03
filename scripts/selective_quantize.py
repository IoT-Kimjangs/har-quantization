"""Selective INT8 quantization of the WISDM or PAMAP2 model: keep chosen ops in float32.

Cause-analysis follow-up. The INT8 models were slower than FP32 and operator profiling
showed LayerNormalization SQUARED_DIFFERENCE (and BATCH_MATMUL, SOFTMAX) running outside
the CPU delegate. This script builds INT8 models with float32 input/output (same setting
and the same 300 calibration windows as the existing INT8 model) but leaves the listed ops
unquantized, then evaluates every model on the full test set.

Variants:
  sel_none     : nothing excluded (control; should predict like the existing INT8 model)
  sel_sqdiff   : SQUARED_DIFFERENCE kept in float32
  sel_outside  : SQUARED_DIFFERENCE, BATCH_MATMUL, SOFTMAX kept in float32
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    'sel_none': [],
    'sel_sqdiff': ['SQUARED_DIFFERENCE'],
    'sel_outside': ['SQUARED_DIFFERENCE', 'BATCH_MATMUL', 'SOFTMAX'],
}
DATASETS = {
    'wisdm': {'prep': ('configs/wisdm-preprocessing.json', 'output_directory'),
              'model': 'configs/wisdm-model.json',
              'quant_result': 'results/2026-11-10-macos-wisdm-quantization'},
    'pamap2': {'prep': ('configs/pamap2.json', 'processed_directory'),
               'model': 'configs/pamap2-model.json',
               'quant_result': 'results/2026-11-10-macos-pamap2-models'},
}


def digest(path):
    import hashlib
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', choices=sorted(DATASETS), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--quant-result', type=Path, help='기본값: 데이터셋별 Mac 양자화 기록')
    parser.add_argument('--float-io-result', type=Path,
                        help='비교할 INT8 실수 입출력 모델 기록(WISDM). 없으면 기존 INT8 입출력 예측과 비교')
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        raise ValueError('프로젝트 가상환경의 Python으로 실행해주세요.')
    resolve = lambda p: p if p.is_absolute() else ROOT / p
    spec = DATASETS[args.dataset]
    output = resolve(args.output)
    quant_dir = resolve(args.quant_result or Path(spec['quant_result']))
    float_io_dir = resolve(args.float_io_result) if args.float_io_result else None
    paths = {name: ROOT / f'models/{args.dataset}_transformer_{name}.tflite' for name in VARIANTS}
    if (output.exists() and any(output.iterdir())) or any(p.exists() for p in paths.values()):
        raise ValueError('기존 결과나 모델이 있습니다. 다른 --output 경로를 쓰거나 기존 파일을 먼저 확인해주세요.')

    prep_file, prep_key = spec['prep']
    prepared = ROOT / json.loads((ROOT / prep_file).read_text(encoding='utf-8'))[prep_key]
    model_config = json.loads((ROOT / spec['model']).read_text(encoding='utf-8'))
    preparation = json.loads((prepared / 'preprocessing-summary.json').read_text(encoding='utf-8'))
    for name, expected in preparation['artifact_sha256'].items():
        if digest(prepared / name) != expected:
            raise ValueError(f'전처리 산출물 해시가 다릅니다: {name}')
    quant = json.loads((quant_dir / 'metrics.json').read_text(encoding='utf-8'))
    keras_path = ROOT / model_config['local_path']
    keras_sha = model_config['sha256']
    if digest(keras_path) != keras_sha:
        raise ValueError('원본 Keras 모델 해시가 기록과 다릅니다.')
    if digest(quant_dir / 'predictions.csv') != quant['predictions_sha256']:
        raise ValueError('기존 양자화 예측 기록 해시가 다릅니다.')

    os.environ['KERAS_BACKEND'] = 'tensorflow'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    sys.path.insert(0, str(ROOT / 'src'))
    import numpy as np
    import tensorflow as tf
    import keras
    from ai_edge_litert.interpreter import Interpreter
    from sklearn.metrics import accuracy_score, f1_score
    from har_quantization.layers import AddPositionEmbedding
    tf.config.set_visible_devices([], 'GPU')

    train = np.load(prepared / 'X_train_s.npy', allow_pickle=False)
    inputs = np.load(prepared / 'X_test_s.npy', allow_pickle=False)
    truth = np.load(prepared / 'y_test.npy', allow_pickle=False)
    train_ids = np.load(prepared / 'train_window_ids.npy', allow_pickle=False)
    selected = np.random.RandomState(42).choice(len(train), min(300, len(train)), replace=False)
    with (quant_dir / 'calibration.csv').open(newline='', encoding='utf-8') as stream:
        recorded = [(int(r['train_index']), int(r['window_id'])) for r in csv.DictReader(stream)]
    if recorded != [(int(i), int(train_ids[i])) for i in selected]:
        raise ValueError('보정 구간이 기존 INT8 변환 기록과 다릅니다.')
    with (quant_dir / 'predictions.csv').open(newline='', encoding='utf-8') as stream:
        prior = list(csv.DictReader(stream))
    fp32_pred = np.array([int(r['fp32_label' if 'fp32_label' in r else 'fp32']) for r in prior])
    if float_io_dir:
        reference_name = 'int8_float_io'
        reference_sha = json.loads((float_io_dir / 'metrics.json').read_text(encoding='utf-8'))['sha256']
        with (float_io_dir / 'predictions.csv').open(newline='', encoding='utf-8') as stream:
            reference_pred = np.array([int(r['int8_float_io']) for r in csv.DictReader(stream)])
    else:
        reference_name = 'int8_full'
        reference_sha = quant['variants']['int8_full']['sha256']
        reference_pred = np.array([int(r['int8_full']) for r in prior])

    def representative_data():
        for i in selected:
            yield [train[i:i + 1].astype(np.float32)]

    model = keras.models.load_model(keras_path, custom_objects={'AddPositionEmbedding': AddPositionEmbedding},
                                    compile=False, safe_mode=True)
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    with tempfile.TemporaryDirectory(prefix=f'{args.dataset}-selective-', dir=ROOT / 'models') as temporary:
        export = Path(temporary) / 'saved_model'
        model.export(str(export), format='tf_saved_model', verbose=False)
        for name, denied in VARIANTS.items():
            print(f'변환·평가: {name} (float32 유지: {denied or "없음"})', flush=True)
            converter = tf.lite.TFLiteConverter.from_saved_model(str(export))
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = representative_data
            options = tf.lite.experimental.QuantizationDebugOptions(denylisted_ops=denied)
            debugger = tf.lite.experimental.QuantizationDebugger(
                converter=converter, debug_dataset=representative_data, debug_options=options)
            paths[name].write_bytes(debugger.get_nondebug_quantized_model())

            interpreter = Interpreter(model_path=str(paths[name]), num_threads=1)
            interpreter.allocate_tensors()
            inp, out = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
            if inp['dtype'] != np.float32 or out['dtype'] != np.float32:
                raise ValueError('입출력이 float32가 아닙니다.')
            tensors = interpreter.get_tensor_details()
            dtype_of = {t['index']: np.dtype(t['dtype']).name for t in tensors}
            op_details = interpreter._get_ops_details()
            ops = Counter(op['op_name'] for op in op_details)
            denied_dtypes = sorted({f"{op['op_name']}:{dtype_of[i]}" for op in op_details
                                    if op['op_name'] in denied for i in op['outputs'] if i >= 0})
            n_labels = int(out['shape'][-1])
            scores = np.empty((len(inputs), n_labels), dtype=np.float32)
            for i in range(len(inputs)):
                interpreter.set_tensor(inp['index'], inputs[i:i + 1])
                interpreter.invoke()
                scores[i] = interpreter.get_tensor(out['index'])[0]
            prediction = scores.argmax(axis=1)
            folder = output / name
            folder.mkdir()
            with (folder / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream, lineterminator='\n')
                writer.writerow(['test_index', 'true_label', name])
                writer.writerows((i, int(truth[i]), int(prediction[i])) for i in range(len(truth)))
            report = {
                'dataset': args.dataset, 'variant': name, 'float32_kept_ops': denied,
                'purpose': 'Selective INT8 quantization: listed ops left unquantized; float32 model input/output.',
                'platform': platform.platform(), 'tensorflow': tf.__version__,
                'source_keras_sha256': keras_sha,
                'calibration': {'windows': len(selected), 'matches_existing_int8_record': True},
                'model_bytes': paths[name].stat().st_size, 'kib': paths[name].stat().st_size / 1024,
                'sha256': digest(paths[name]),
                'op_counts': dict(sorted(ops.items())),
                'tensor_dtype_counts': dict(Counter(dtype_of.values())),
                'kept_op_output_dtypes': denied_dtypes,
                'accuracy_percent': float(accuracy_score(truth, prediction) * 100),
                'macro_f1_percent': float(f1_score(truth, prediction, labels=np.arange(n_labels),
                                                   average='macro', zero_division=0) * 100),
                'correct': int((prediction == truth).sum()),
                'agreement_with_fp32_percent': float((prediction == fp32_pred).mean() * 100),
                'reference_int8_model': reference_name, 'reference_int8_sha256': reference_sha,
                'agreement_with_reference_int8_percent': float((prediction == reference_pred).mean() * 100),
            }
            report['predictions_sha256'] = digest(folder / 'predictions.csv')
            (folder / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            summary[name] = {k: report[k] for k in ('kib', 'accuracy_percent', 'correct', 'agreement_with_fp32_percent',
                                                    'agreement_with_reference_int8_percent', 'kept_op_output_dtypes')}
            summary[name]['delegate_partitions'] = int(ops.get('DELEGATE', 0))
            print(json.dumps(summary[name], ensure_ascii=False), flush=True)
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
