 🤖 Smart AI Face Recognition Attendance System

📌 Overview

Smart AI Face Recognition Attendance System is an intelligent attendance management application that automatically detects and recognizes students using facial recognition technology. The system captures live video from a webcam, identifies registered students in real time, and records attendance directly into a database without manual intervention.

🚀 Features

* Real-time face detection using webcam
* AI-powered face recognition
* Automatic attendance marking
* Unknown person detection
* Admin registration uses the same live `/video` camera stream as the home page; captured faces are added to the OpenCV LBPH recognizer immediately and saved in SQLite with student profile details
* Students page lists every database registration with department, class/section, and registration time
* Duplicate attendance prevention
* Live camera monitoring
* Attendance dashboard with statistics
* Student management system
* Attendance export to Excel
* Secure admin login authentication
* Attendance reset functionality
* Responsive web-based interface
* 
 🛠 Technologies Used:

 Frontend

* HTML5
* CSS3
* Bootstrap 5
* JavaScript
* Jinja2 Templates

Backend :

* Python
* Flask Framework

Database :

* SQLite3 for offline attendance storage
* PostgreSQL for central attendance synchronization

 Artificial Intelligence & Computer Vision :

* OpenCV
* Face Recognition Library
* dlib
* NumPy

Data Processing :

* Pandas
* Pickle


 🏗 System Architecture

1. Camera captures live video stream.
2. OpenCV processes video frames.
3. Face Detection identifies faces.
4. Face Recognition compares detected faces with trained encodings.
5. Recognized student names are matched.
6. Registered face encodings and student details are stored in SQLite.
7. Attendance records include the student's department and class/section.
8. Dashboard displays attendance records in real time.
9. Admin can monitor and export attendance reports.

-

 📂 Project Structure

Attendance_Project/

├── app.py

├── attendance.db

├── trainer/

│ └── encodings.pkl

├── DataSets/

│ ├── Student1/

│ ├── Student2/

│ └── ...

├── templates/

│ ├── home.html

│ ├── dashboard.html

│ ├── login.html

│ ├── attendance.html

│ ├── students.html

│ └── settings.html

├── static/

│ ├── style.css

│ └── script.js

└── README.md



 🔐 Authentication

Admin authentication is implemented using Flask Session Management.

Default Credentials:

Username: -------

Password: -------

 📊 Dashboard Functions

* Total Students Count
* Present Students Count
* AI Recognition Accuracy
* Unknown Face Count
* Live Camera Feed
* Recent Attendance Records
* System Status Monitoring

 📈 Future Enhancements

* Email Notifications
* Mobile Application Support
* Multi-Camera Support
* Face Mask Detection
* Deep Learning Based Recognition
* Attendance Analytics Dashboard
* Role-Based Access Control


 ▶️ Installation

 Clone Repository

git clone https://github.com/Johnson07-ghub/Smart-AI-Face-Recognition-Attendance-System.git

Create Virtual Environment

python -m venv venv

 Activate Environment

Windows:

venv\Scripts\activate

 Install Dependencies

pip install -r requirements.txt

### Optional central PostgreSQL attendance server

The app always records attendance locally in `attendance.db`. To upload records
to a central PostgreSQL database, set `POSTGRES_DSN` to a connection string for
the database (for example,
`postgresql://attendance_user:password@db-host:5432/attendance`) before
starting the app. The app creates an `attendance_records` table if needed and
checks for unsynchronized local records every 15 seconds. Failed uploads remain
queued locally and are retried when the database becomes reachable. Set
`ATTENDANCE_SYNC_INTERVAL` to change the retry interval in seconds.

 Run Application

python app.py

 Open Browser

http://127.0.0.1:5000

 🎯 Project Outcome

The system successfully automates attendance management using Artificial Intelligence and Computer Vision techniques, reducing manual effort, improving accuracy, and providing real-time attendance monitoring through a user-friendly dashboard.

👨‍💻 Developer

Johnson

AI & Machine Learning Enthusiast

Python Developer

Computer Vision Projects
