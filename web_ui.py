"""Serve Pawprint and run the model locally."""

import argparse
import base64
from dataclasses import asdict
from pathlib import Path
from threading import Lock, Timer
from urllib.error import URLError
from urllib.request import urlopen
import webbrowser

from flask import Flask, jsonify, request, send_from_directory
import numpy as np
from PIL import Image, UnidentifiedImageError
from werkzeug.serving import make_server

from pet_model import PIXELS, PetClassifier


ROOT = Path(__file__).resolve().parent
WEB = ROOT / 'assets' / 'web'
app = Flask(__name__, static_folder=str(WEB), static_url_path='/assets')
app.config['MAX_CONTENT_LENGTH'] = 1_500_000
model_lock = Lock()
classifier = None


@app.get('/')
def index():
    return send_from_directory(WEB, 'index.html')


@app.get('/fonts/<name>')
def font(name):
    return send_from_directory(ROOT / 'assets' / 'fonts', name)


@app.get('/health')
def health():
    return 'cats-dogs-workbench'


def uploaded_input(field):
    with Image.open(request.files[field].stream) as image:
        if image.size != (PIXELS, PIXELS):
            raise ValueError('Unexpected input shape')
        return image.convert('RGB')


def encode_map(values):
    low = values.min(axis=(0, 1))
    high = values.max(axis=(0, 1))
    span = np.maximum(high - low, np.finfo(np.float32).tiny)
    scaled = ((values - low) / span * 255).clip(0, 255).astype(np.uint8)
    # Store whole channels together so the browser can draw one without another request.
    ordered = np.ascontiguousarray(scaled.transpose(2, 0, 1))
    return {'width': values.shape[1], 'height': values.shape[0], 'channels': values.shape[2],
            'low': low.tolist(), 'high': high.tolist(), 'pixels': base64.b64encode(ordered).decode('ascii')}


@app.post('/api/analyze')
def analyze():
    global classifier
    try:
        edited = uploaded_input('edited')
        original = uploaded_input('original') if 'original' in request.files else None
    except (KeyError, ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError):
        return jsonify(error='تصویر قابل خواندن نیست.'), 400

    try:
        with model_lock:
            if classifier is None:
                classifier = PetClassifier()
            if request.form.get('inspect') == '1':
                snapshot = classifier.inspect(edited)
                response = {
                    'edited': asdict(snapshot.prediction),
                    'maps': {key: encode_map(values) for key, values in snapshot.arrays.items()
                             if key in ('early', 'middle', 'deep')},
                }
                response['maps']['pool'] = encode_map(snapshot.arrays['pool'].reshape(32, 40, 1))
                if original is not None:
                    response['original'] = asdict(classifier.predict([original])[0])
            else:
                edited_prediction, *original_prediction = classifier.predict(
                    [edited] if original is None else [edited, original]
                )
                response = {'edited': asdict(edited_prediction)}
                if original_prediction:
                    response['original'] = asdict(original_prediction[0])
    except Exception:
        app.logger.exception('Analysis failed')
        return jsonify(error='مدل آماده نشد. پنجرهٔ اجرای برنامه را بررسی کن.'), 500
    return jsonify(response), 200, {'Cache-Control': 'no-store'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    existing = f'http://127.0.0.1:{args.port}'
    if args.port:
        try:
            with urlopen(f'{existing}/health', timeout=.4) as response:
                if response.read(64) == b'cats-dogs-workbench':
                    if not args.no_browser:
                        webbrowser.open(existing)
                    return
        except (URLError, TimeoutError):
            pass
    try:
        server = make_server('127.0.0.1', args.port, app, threaded=True)
    except SystemExit:
        server = make_server('127.0.0.1', 0, app, threaded=True)
    local_url = f'http://127.0.0.1:{server.server_port}'
    print(f'Cats and Dogs: {local_url}', flush=True)
    if not args.no_browser:
        Timer(.2, webbrowser.open, args=[local_url]).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
