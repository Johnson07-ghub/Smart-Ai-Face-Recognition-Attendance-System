from contextlib import closing
from flask import (
    Flask,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    Response,
    send_file,
    session,
    url_for,
)
import cv2
import sqlite3
from datetime import datetime
from io import BytesIO
import pickle
import pandas as pd
import os
import face_recognition
import numpy as np
import uuid
import json
import threading
import base64
from central_sync import initialize_local_sync_schema, start_sync_worker

app = Flask(__name__)
app.secret_key = "attendance_secret_key"

# ================= DATABASE =================

DATABASE_PATH = os.path.join(app.root_path, "attendance.db")
UNKNOWN_PHOTO_DIR = os.path.join(
    app.root_path,
    "static",
    "unknown_faces"
)

def get_db_connection():
    return sqlite3.connect(DATABASE_PATH)

with closing(get_db_connection()) as conn:
    with conn:
        cursor = conn.cursor()
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            name TEXT,
            time TEXT
        )
        """)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL COLLATE NOCASE UNIQUE,
            department TEXT NOT NULL,
            class_section TEXT NOT NULL,
            face_encoding TEXT NOT NULL,
            face_image BLOB NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS registration_drafts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            face_encoding TEXT NOT NULL,
            face_image BLOB NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """)

        columns = {
            column[1]
            for column in cursor.execute(
                "PRAGMA table_info(attendance)"
            ).fetchall()
        }

        if "photo_path" not in columns:
            cursor.execute(
                "ALTER TABLE attendance ADD COLUMN photo_path TEXT"
            )
        if "student_id" not in columns:
            cursor.execute(
                "ALTER TABLE attendance ADD COLUMN student_id INTEGER"
            )
        initialize_local_sync_schema(conn)

# ================= LOAD MODEL =================

with open("trainer/encodings.pkl", "rb") as f:
    data = pickle.load(f)

known_encodings = data["encodings"]
known_names = data["names"]

REGISTERED_FACE_SIZE = (128, 128)
REGISTERED_FACE_THRESHOLD = 80.0
registered_face_state = (None, {})


def _prepare_registered_face(face_image):
    if face_image.ndim == 3:
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_image

    gray = cv2.resize(
        gray,
        REGISTERED_FACE_SIZE,
        interpolation=cv2.INTER_AREA,
    )
    return cv2.equalizeHist(gray)


def _reload_registered_face_model():
    global registered_face_state

    with closing(get_db_connection()) as conn:
        students = conn.execute("""
        SELECT id, face_image
        FROM students
        ORDER BY id
        """).fetchall()

    face_images = []
    labels = []
    student_names = {}

    for student_id, image_blob in students:
        image = cv2.imdecode(
            np.frombuffer(image_blob, dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        if image is None:
            app.logger.warning(
                "Ignoring unreadable saved face image for student id %s",
                student_id,
            )
            continue

        face_images.append(_prepare_registered_face(image))
        labels.append(student_id)

    if not face_images:
        registered_face_state = (None, {})
        return

    face_module = getattr(cv2, "face", None)
    recognizer_factory = getattr(
        face_module,
        "LBPHFaceRecognizer_create",
        None,
    )
    if recognizer_factory is None:
        raise RuntimeError(
            "Registered-face recognition requires opencv-contrib-python. "
            "Install the project requirements and restart the app."
        )

    with closing(get_db_connection()) as conn:
        student_names = {
            student_id: name
            for student_id, name in conn.execute(
                "SELECT id, name FROM students"
            ).fetchall()
        }

    recognizer = recognizer_factory()
    recognizer.train(
        face_images,
        np.asarray(labels, dtype=np.int32),
    )
    registered_face_state = (recognizer, student_names)


def _recognize_registered_face(face_image):
    recognizer, student_names = registered_face_state
    if recognizer is None:
        return None

    label, confidence = recognizer.predict(
        _prepare_registered_face(face_image)
    )
    if confidence <= REGISTERED_FACE_THRESHOLD:
        return student_names.get(int(label))
    return None


_reload_registered_face_model()

camera = None
latest_camera_frame = None
latest_camera_frame_lock = threading.Lock()
last_name = ""
stable_count = 0
required_frames = 3

# ================= ATTENDANCE =================
def mark_attendance(name, photo_path=None):

    with closing(get_db_connection()) as conn:
        with conn:
            cursor = conn.cursor()

            now = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            if name == "Unknown Person":
                if photo_path is None:
                    raise ValueError(
                        "An unknown-person attendance record requires a photo."
                    )

                cursor.execute("""
                INSERT INTO attendance(
                    name, time, photo_path, student_id, sync_id
                )
                VALUES (?, ?, ?, NULL, ?)
                """, (name, now, photo_path, str(uuid.uuid4())))
                return

            student = cursor.execute(
                "SELECT id FROM students WHERE name=?",
                (name,)
            ).fetchone()
            student_id = student[0] if student else None

            cursor.execute("""
            SELECT 1
            FROM attendance
            WHERE name=?
            AND date(time)=date('now')
            """, (name,))

            if cursor.fetchone() is None:
                cursor.execute("""
                INSERT INTO attendance(
                    name, time, photo_path, student_id, sync_id
                )
                VALUES (?, ?, NULL, ?, ?)
                """, (name, now, student_id, str(uuid.uuid4())))


def capture_unknown_face(frame, face_location, source_frame):
    top, right, bottom, left = face_location

    scale_x = source_frame.shape[1] / frame.shape[1]
    scale_y = source_frame.shape[0] / frame.shape[0]

    top = int(top * scale_y)
    right = int(right * scale_x)
    bottom = int(bottom * scale_y)
    left = int(left * scale_x)

    padding_x = max((right - left) // 4, 10)
    padding_y = max((bottom - top) // 4, 10)

    top = max(0, top - padding_y)
    right = min(source_frame.shape[1], right + padding_x)
    bottom = min(source_frame.shape[0], bottom + padding_y)
    left = max(0, left - padding_x)

    face_image = source_frame[top:bottom, left:right]
    if face_image.size == 0:
        raise ValueError("Unable to capture the detected face.")

    os.makedirs(UNKNOWN_PHOTO_DIR, exist_ok=True)
    filename = f"unknown_{uuid.uuid4().hex}.jpg"
    photo_path = os.path.join(UNKNOWN_PHOTO_DIR, filename)

    if not cv2.imwrite(photo_path, face_image):
        raise OSError(f"Could not save unknown-person photo: {photo_path}")

    return filename

# ================= VIDEO STREAM =================
def _generate_frames(record_attendance=True):

    global latest_camera_frame
    global last_name
    global stable_count
    global last_marked_name
    last_name = ""
    stable_count = 0
    required_frames = 3
    last_marked_name = ""
    unknown_recorded = False

    while True:

        success, frame = camera.read()

        if not success:
            stable_count = 0
            last_name = ""
            continue

        source_frame = frame
        with latest_camera_frame_lock:
            latest_camera_frame = source_frame.copy()

        frame = cv2.resize(
            frame,
            (0, 0),
            fx=0.5,
            fy=0.5
        )

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        face_locations = face_recognition.face_locations(
            rgb,
            number_of_times_to_upsample=1,
            model="hog"
        )

        face_encodings = face_recognition.face_encodings(
            rgb,
            face_locations
        )

        if len(face_encodings) == 0:
            stable_count = 0
            last_name = ""
            unknown_recorded = False

        for face_encoding, face_location in zip(
            face_encodings,
            face_locations
        ):

            name = "Unknown Person"
            current_name = "Unknown Person"
            top, right, bottom, left = face_location
            registered_name = _recognize_registered_face(
                frame[top:bottom, left:right]
            )

            if registered_name is not None:
                current_name = registered_name
            else:
                matches = face_recognition.compare_faces(
                    known_encodings,
                    face_encoding,
                    tolerance=0.45
                )

                face_distances = face_recognition.face_distance(
                    known_encodings,
                    face_encoding
                )

                if len(face_distances) > 0:
                    best_match = np.argmin(face_distances)
                    if (
                        matches[best_match]
                        and face_distances[best_match] < 0.45
                    ):
                        current_name = known_names[best_match]

            if current_name == last_name:

                stable_count += 1

            else:

                stable_count = 1
                last_name = current_name

            if stable_count >= required_frames:

                name = current_name

                if record_attendance:
                    if (
                        name != "Unknown Person"
                        and
                        name != last_marked_name
                    ):

                        mark_attendance(name)
                        last_marked_name = name

                    elif name == "Unknown Person" and not unknown_recorded:
                        photo_path = capture_unknown_face(
                            frame,
                            face_location,
                            source_frame
                        )
                        mark_attendance(name, photo_path)
                        unknown_recorded = True
                    elif name != "Unknown Person":
                        unknown_recorded = False

            else:

                name = "Detecting..."

            if name == "Unknown Person":
                color = (0, 0, 255)

            elif name == "Detecting...":
                color = (0, 255, 255)

            else:
                color = (0, 255, 0)

            cv2.rectangle(
                frame,
                (left, top),
                (right, bottom),
                color,
                2
            )

            cv2.putText(
                frame,
                name,
                (left, top - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        ret, buffer = cv2.imencode(
            ".jpg",
            frame
        )

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame +
            b'\r\n'
        )


def generate_frames(record_attendance=True):
    global camera
    global latest_camera_frame

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    with latest_camera_frame_lock:
        latest_camera_frame = None

    try:
        yield from _generate_frames(record_attendance)
    finally:
        camera.release()
        camera = None
        with latest_camera_frame_lock:
            latest_camera_frame = None



# ================= LOGIN =================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if username == "admin" and password == "admin":

            session["user"] = "admin"
            return redirect("/dashboard")

        return "Invalid Credentials"

    return render_template("login.html")

# ================= LOGOUT =================

@app.route("/logout")
def logout():

    session.clear()
    return redirect("/home")

# ================= HOME =================
@app.route("/")
def index():
    return redirect(url_for("home"))


@app.route("/home")
def home():
    return render_template("home.html")
# ================= DASHBOARD =================

@app.route("/dashboard")
def dashboard():

    print("SESSION =", session)

    if "user" not in session:
        return redirect("/login")

    with closing(get_db_connection()) as conn_dash:
        cursor_dash = conn_dash.cursor()

        cursor_dash.execute("""
        SELECT a.rowid, a.name, a.time, a.photo_path,
               COALESCE(s.department, 'Data not found'),
               COALESCE(s.class_section, 'Data not found')
        FROM attendance AS a
        LEFT JOIN students AS s
          ON s.id=a.student_id
          OR (a.student_id IS NULL AND s.name=a.name)
        ORDER BY a.time DESC
        """)
        records = cursor_dash.fetchall()

        cursor_dash.execute("""
        SELECT COUNT(DISTINCT name)
        FROM attendance
        WHERE name!='Unknown Person'
        AND date(time)=date('now')
        """)
        total_attendance = cursor_dash.fetchone()[0]

        cursor_dash.execute("""
        SELECT COUNT(*)
        FROM attendance
        WHERE name='Unknown Person'
        """)
        result = cursor_dash.fetchone()
        unknown_faces = result[0] if result else 0

        registered_names = {
            row[0]
            for row in cursor_dash.execute(
                "SELECT name FROM students"
            ).fetchall()
        }

    # Total Students
    dataset_path = "DataSets"

    if os.path.isdir(dataset_path):

        registered_names.update(
            folder
            for folder in os.listdir(dataset_path)
            if os.path.isdir(
                os.path.join(dataset_path, folder)
            )
        )

    total_students = len(registered_names)

    # AI Accuracy
    ai_accuracy = "90.5%"

    return render_template(
        "dashboard.html",
        records=records,
        total_students=total_students,
        total_attendance=total_attendance,
        unknown_faces=unknown_faces,
        ai_accuracy=ai_accuracy
    )
# ================= ATTENDANCE PAGE =================

@app.route("/attendance")
def attendance():

    if "user" not in session:
        return redirect("/login")

    with closing(get_db_connection()) as conn:
        records = conn.execute("""
        SELECT a.rowid, a.name, a.time, a.photo_path,
               COALESCE(s.department, 'Data not found'),
               COALESCE(s.class_section, 'Data not found')
        FROM attendance AS a
        LEFT JOIN students AS s
          ON s.id=a.student_id
          OR (a.student_id IS NULL AND s.name=a.name)
        ORDER BY a.time DESC
        """).fetchall()

    return render_template(
        "attendance.html",
        records=records
    )


@app.route("/unknown-photo/<int:record_id>")
def unknown_photo(record_id):
    if "user" not in session:
        return redirect("/login")

    with closing(get_db_connection()) as conn:
        row = conn.execute("""
        SELECT photo_path
        FROM attendance
        WHERE rowid=? AND name='Unknown Person'
        """, (record_id,)).fetchone()

    if row is None or not row[0]:
        abort(404)

    filename = row[0]
    if os.path.basename(filename) != filename:
        abort(404)

    photo_path = os.path.join(UNKNOWN_PHOTO_DIR, filename)
    if not os.path.isfile(photo_path):
        abort(404)

    return send_file(photo_path, mimetype="image/jpeg")


# ================= STUDENTS PAGE =================

@app.route("/register")
def register():

    if "user" not in session:
        return redirect("/login")

    return render_template("register.html")


@app.route("/register/capture", methods=["POST"])
def capture_registration_face():
    if "user" not in session:
        return jsonify({"error": "Admin login required."}), 401

    with latest_camera_frame_lock:
        frame = (
            latest_camera_frame.copy()
            if latest_camera_frame is not None
            else None
        )
    if frame is None:
        return jsonify({
            "error": "The live camera is not ready. Wait for the video to load and try again."
        }), 503

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb)
    if not locations:
        return jsonify({
            "error": "No clear face detected. Face the camera and try again."
        }), 400

    encodings = face_recognition.face_encodings(rgb, locations)
    if not encodings:
        return jsonify({
            "error": "Could not create a face encoding. Please try again."
        }), 400

    top, right, bottom, left = locations[0]
    face_image = frame[top:bottom, left:right]
    encoded, buffer = cv2.imencode(".jpg", face_image)
    if not encoded:
        return jsonify({"error": "Could not save the captured face."}), 500

    with closing(get_db_connection()) as conn:
        with conn:
            cursor = conn.execute("""
            INSERT INTO registration_drafts(face_encoding, face_image)
            VALUES (?, ?)
            """, (
                json.dumps(np.asarray(encodings[0], dtype=np.float64).tolist()),
                buffer.tobytes(),
            ))
            draft_id = cursor.lastrowid

    return jsonify({
        "draft_id": draft_id,
        "face_image": base64.b64encode(buffer.tobytes()).decode("ascii"),
    }), 201


@app.route("/register/complete", methods=["POST"])
def complete_registration():
    if "user" not in session:
        return jsonify({"error": "Admin login required."}), 401

    name = request.form.get("name", "").strip()
    department = request.form.get("department", "").strip()
    class_section = request.form.get("class_section", "").strip()

    if not name or not department or not class_section:
        return jsonify({
            "error": "Name, department, and class with section are required."
        }), 400

    try:
        draft_id = int(request.form.get("draft_id", ""))
    except ValueError:
        return jsonify({"error": "Capture a face before saving the student."}), 400

    try:
        with closing(get_db_connection()) as conn:
            with conn:
                draft = conn.execute("""
                SELECT face_encoding, face_image
                FROM registration_drafts
                WHERE id=?
                """, (draft_id,)).fetchone()

                if draft is None:
                    return jsonify({
                        "error": "The saved face capture has expired. Capture it again."
                    }), 404

                cursor = conn.execute("""
                INSERT INTO students(
                    name, department, class_section, face_encoding, face_image
                )
                VALUES (?, ?, ?, ?, ?)
                """, (
                    name,
                    department,
                    class_section,
                    draft[0],
                    draft[1],
                ))
                student_id = cursor.lastrowid
                conn.execute(
                    "DELETE FROM registration_drafts WHERE id=?",
                    (draft_id,)
                )
    except sqlite3.IntegrityError:
        return jsonify({
            "error": "A student with this name is already registered."
        }), 409

    _reload_registered_face_model()

    return jsonify({
        "message": f"{name} was registered successfully.",
        "student_id": student_id,
    }), 201


@app.route("/students")
def students():

    if "user" not in session:
        return redirect("/login")

    dataset_path = os.path.join(app.root_path, "DataSets")

    if os.path.exists(dataset_path):
        dataset_students = {
            folder
            for folder in os.listdir(dataset_path)
            if os.path.isdir(os.path.join(dataset_path, folder))
        }
    else:
        dataset_students = set()

    with closing(get_db_connection()) as conn:
        registered_students = conn.execute("""
        SELECT name, department, class_section, created_at
        FROM students
        ORDER BY name COLLATE NOCASE
        """).fetchall()

    registered_names = {row[0].casefold() for row in registered_students}
    dataset_students = sorted(
        (
            name for name in dataset_students
            if name.casefold() not in registered_names
        ),
        key=str.casefold,
    )

    return render_template(
        "students.html",
        students=registered_students,
        dataset_students=dataset_students,
    )

# ================= SETTINGS PAGE =================

@app.route("/settings")
def settings():

    if "user" not in session:
        return redirect("/login")

    return render_template("settings.html")

# ================= VIDEO FEED =================

@app.route("/video")
def video():

    return Response(
        generate_frames(record_attendance=request.args.get("mode") != "register"),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

# ================= API =================

@app.route("/api/attendance")
def api_attendance():

    with closing(get_db_connection()) as conn:
        data = conn.execute("""
        SELECT a.rowid, a.name, a.time, a.photo_path,
               COALESCE(s.department, 'Data not found'),
               COALESCE(s.class_section, 'Data not found')
        FROM attendance AS a
        LEFT JOIN students AS s
          ON s.id=a.student_id
          OR (a.student_id IS NULL AND s.name=a.name)
        ORDER BY a.time DESC
        LIMIT 20
        """).fetchall()

    return jsonify({
        "records": [
            {
                "name": r[1],
                "time": r[2],
                "department": r[4],
                "class_section": r[5],
                "photo_url": (
                    url_for("unknown_photo", record_id=r[0])
                    if r[1] == "Unknown Person" and r[3]
                    else None
                )
            }
            for r in data
        ]
    })

# ================= EXPORT =================

@app.route("/export")
def export():

    with closing(get_db_connection()) as conn:
        data = conn.execute("""
        SELECT a.name,
               COALESCE(s.department, 'Data not found'),
               COALESCE(s.class_section, 'Data not found'),
               a.time
        FROM attendance AS a
        LEFT JOIN students AS s
          ON s.id=a.student_id
          OR (a.student_id IS NULL AND s.name=a.name)
        ORDER BY a.time DESC
        """).fetchall()

    df = pd.DataFrame(
        data,
        columns=["Name", "Department", "Class & Section", "Time"]
    )

    workbook = BytesIO()
    df.to_excel(workbook, index=False)
    workbook.seek(0)

    return send_file(
        workbook,
        as_attachment=True,
        download_name="attendance.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
# ============= Reset attendance data ================
@app.route("/reset_unknown")
def reset_unknown():

    with closing(get_db_connection()) as conn:
        with conn:
            photo_names = [
                row[0]
                for row in conn.execute("""
                SELECT photo_path
                FROM attendance
                WHERE name='Unknown Person'
                """).fetchall()
                if row[0]
            ]
            conn.execute("""
            DELETE FROM attendance
            WHERE name='Unknown Person'
            """)

    for filename in photo_names:
        if os.path.basename(filename) == filename:
            photo_path = os.path.join(UNKNOWN_PHOTO_DIR, filename)
            if os.path.isfile(photo_path):
                os.remove(photo_path)

    return redirect("/dashboard")


@app.route("/reset_attendance")
def reset_attendance():

    with closing(get_db_connection()) as conn:
        with conn:
            photo_names = [
                row[0]
                for row in conn.execute(
                    "SELECT photo_path FROM attendance"
                ).fetchall()
                if row[0]
            ]
            conn.execute("DELETE FROM attendance")

    for filename in photo_names:
        if os.path.basename(filename) == filename:
            photo_path = os.path.join(UNKNOWN_PHOTO_DIR, filename)
            if os.path.isfile(photo_path):
                os.remove(photo_path)

    return redirect("/dashboard")
# ================= RUN =================

start_sync_worker(DATABASE_PATH)

if __name__ == "__main__":

    app.run(debug=False)