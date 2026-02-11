import os
import io
import csv
import json
from datetime import datetime, date

from flask import Flask, render_template, request, jsonify, send_file, abort
import numpy as np
from PIL import Image
import cv2
from deepface import DeepFace

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
STUDENTS_DIR = os.path.join(APP_ROOT, "students")
ATTENDANCE_CSV = os.path.join(APP_ROOT, "attendance.csv")

app = Flask(__name__)

# DeepFace models: VGG-Face, Facenet, Facenet512, OpenFace, DeepFace, DeepID, ArcFace, Dlib, SFace
# For best accuracy use Facenet512 or ArcFace; for speed use Facenet or OpenFace
FACE_MODEL = "Facenet"  # good balance of speed and accuracy
DETECTOR = "opencv"  # options: opencv, ssd, dlib, mtcnn, retinaface (opencv is fastest)
DISTANCE_METRIC = "cosine"  # cosine, euclidean, euclidean_l2


def load_known_faces(force_rebuild: bool = False):
    """Load known faces from students folder.
    
    Uses a simple disk cache inside the `students/` folder:
      - .student_db.json (list of [{name, image_path}])
    
    DeepFace will build its own representation database on first use.
    If `force_rebuild` is True, the cache will be ignored and rebuilt.
    """
    if not os.path.exists(STUDENTS_DIR):
        os.makedirs(STUDENTS_DIR)

    cache_db = os.path.join(STUDENTS_DIR, '.student_db.json')
    
    # find all image files
    latest_mtime = 0.0
    image_files = []
    for fname in sorted(os.listdir(STUDENTS_DIR)):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')) and not fname.startswith('.'):
            path = os.path.join(STUDENTS_DIR, fname)
            try:
                m = os.path.getmtime(path)
                if m > latest_mtime:
                    latest_mtime = m
                name = os.path.splitext(fname)[0]
                image_files.append({'name': name, 'path': path})
            except OSError:
                continue

    # attempt to use cache unless force_rebuild or cache missing/outdated
    if not force_rebuild and os.path.exists(cache_db):
        try:
            with open(cache_db, 'r', encoding='utf-8') as f:
                cached = json.load(f)
            cached_mtime = float(cached.get('latest_mtime', 0))
            if cached_mtime >= latest_mtime:
                students = cached.get('students', [])
                # validate paths still exist
                valid = [s for s in students if os.path.exists(s['path'])]
                if len(valid) == len(students):
                    app.logger.info(f'Loaded {len(valid)} students from cache')
                    return valid
        except Exception as e:
            app.logger.warning(f'Failed to load cache (will rebuild): {e}')

    # save cache
    try:
        with open(cache_db, 'w', encoding='utf-8') as f:
            json.dump({
                'latest_mtime': latest_mtime,
                'saved_at': datetime.now().isoformat(),
                'students': image_files
            }, f, indent=2)
        app.logger.info(f'Cached {len(image_files)} student records')
    except Exception as e:
        app.logger.warning(f'Failed to write cache: {e}')

    return image_files


# load on startup
KNOWN_STUDENTS = load_known_faces()


def ensure_csv():
    if not os.path.exists(ATTENDANCE_CSV):
        with open(ATTENDANCE_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['name', 'timestamp', 'date'])


def read_all_entries():
    ensure_csv()
    entries = []
    with open(ATTENDANCE_CSV, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            entries.append(r)
    return entries


def mark_attendance(name):
    ensure_csv()
    today_str = date.today().isoformat()
    entries = read_all_entries()
    already = any(e['name'] == name and e['date'] == today_str for e in entries)
    if already:
        return False
    ts = datetime.now().isoformat(timespec='seconds')
    with open(ATTENDANCE_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([name, ts, today_str])
    return True


@app.route('/')
def index():
    known_names = [s['name'] for s in KNOWN_STUDENTS]
    return render_template('index.html', known_names=known_names)


@app.route('/reload_known', methods=['POST'])
def reload_known():
    """Reload known faces. Accepts JSON { "force": true } to force re-scan."""
    global KNOWN_STUDENTS
    data = request.get_json(silent=True) or {}
    force = bool(data.get('force'))
    KNOWN_STUDENTS = load_known_faces(force_rebuild=force)
    known_names = [s['name'] for s in KNOWN_STUDENTS]
    return jsonify({'status': 'ok', 'count': len(KNOWN_STUDENTS), 'names': known_names, 'force': force})


def image_from_bytes(byte_data):
    """Convert bytes to numpy array (BGR format for OpenCV)."""
    img = Image.open(io.BytesIO(byte_data)).convert('RGB')
    arr = np.array(img)
    # convert RGB to BGR for OpenCV/DeepFace
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


@app.route('/identify', methods=['POST'])
def identify():
    """Identify faces in uploaded image and mark attendance."""
    img_bytes = None
    if 'image' in request.files:
        f = request.files['image']
        img_bytes = f.read()
    else:
        data = request.get_json(silent=True) or {}
        b64 = data.get('image_base64')
        if b64:
            if b64.startswith('data:'):
                b64 = b64.split(',', 1)[1]
            import base64
            try:
                img_bytes = base64.b64decode(b64)
            except Exception as e:
                return jsonify({'error': f'Invalid base64 image: {e}'}), 400

    if not img_bytes:
        return jsonify({'error': 'No image provided'}), 400

    try:
        img_arr = image_from_bytes(img_bytes)
    except Exception as e:
        return jsonify({'error': f'Cannot parse image: {e}'}), 400

    # Save temp image for deepface (it needs file path)
    temp_path = os.path.join(APP_ROOT, '.temp_upload.jpg')
    try:
        cv2.imwrite(temp_path, img_arr)
    except Exception as e:
        return jsonify({'error': f'Cannot save temp image: {e}'}), 400

    if len(KNOWN_STUDENTS) == 0:
        return jsonify({'matches': [], 'message': 'No known students loaded'}), 200

    results = []
    
    # Try to find faces in the uploaded image using DeepFace
    try:
        # Extract faces from uploaded image
        faces = DeepFace.extract_faces(
            img_path=temp_path,
            detector_backend=DETECTOR,
            enforce_detection=False
        )
        
        if not faces or len(faces) == 0:
            return jsonify({'matches': [], 'message': 'No face detected'}), 200

        # For each detected face, find best match from known students
        for face_idx, face_obj in enumerate(faces):
            best_match = None
            best_distance = float('inf')
            
            # Compare with each known student
            for student in KNOWN_STUDENTS:
                try:
                    # Verify face similarity
                    result = DeepFace.verify(
                        img1_path=temp_path,
                        img2_path=student['path'],
                        model_name=FACE_MODEL,
                        detector_backend=DETECTOR,
                        distance_metric=DISTANCE_METRIC,
                        enforce_detection=False
                    )
                    
                    distance = result.get('distance', float('inf'))
                    verified = result.get('verified', False)
                    threshold = result.get('threshold', 0.4)
                    
                    # Keep track of best match
                    if distance < best_distance:
                        best_distance = distance
                        if verified or distance < threshold:
                            best_match = {
                                'name': student['name'],
                                'distance': distance,
                                'threshold': threshold,
                                'verified': verified
                            }
                
                except Exception as e:
                    app.logger.warning(f"Failed to verify against {student['name']}: {e}")
                    continue
            
            # Mark attendance if we found a match
            if best_match:
                marked = mark_attendance(best_match['name'])
                results.append({
                    'name': best_match['name'],
                    'distance': round(best_distance, 4),
                    'threshold': best_match['threshold'],
                    'marked': marked
                })
            else:
                results.append({
                    'name': None,
                    'distance': None,
                    'marked': False
                })
    
    except Exception as e:
        app.logger.error(f"DeepFace error: {e}")
        return jsonify({'error': f'Face recognition failed: {str(e)}'}), 500
    
    finally:
        # Clean up temp file
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except Exception:
            pass

    return jsonify({'matches': results, 'faces_found': len(results)}), 200


@app.route('/download')
def download():
    ensure_csv()
    if not os.path.exists(ATTENDANCE_CSV):
        abort(404)
    return send_file(ATTENDANCE_CSV, as_attachment=True, download_name='attendance.csv', mimetype='text/csv')


@app.route('/known')
def known():
    known_names = [s['name'] for s in KNOWN_STUDENTS]
    return jsonify({'names': known_names})


@app.route('/attendance')
def attendance():
    entries = read_all_entries()
    return jsonify({'count': len(entries), 'entries': entries[-200:]})


@app.route('/clear', methods=['POST'])
def clear():
    """Clear attendance CSV (keeps header)."""
    ensure_csv()
    with open(ATTENDANCE_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['name', 'timestamp', 'date'])
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    ensure_csv()
    app.run(host='0.0.0.0', port=5000, debug=True)
