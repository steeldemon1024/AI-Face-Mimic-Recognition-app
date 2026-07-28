AI Face Mimic Recognition
A Python webcam app for real-time face detection, known-person recognition, and visible facial-expression estimation.

The app uses MediaPipe for smoother face detection and landmark tracking, OpenCV for the camera window and fallback detection, and DeepFace for emotion analysis. Emotion predictions are smoothed over time to reduce label flicker.

Features
Real-time webcam preview

MediaPipe face detection and face mesh landmark points

OpenCV fallback face detection

Optional known-person recognition from local reference photos

Smoothed expression labels for a steadier display

Local-first workflow: reference face photos stay on your machine

Expression Labels
The app estimates visible facial mimic labels such as:

Plaintext
happy, neutral, sad, angry, surprised, disgusted, fearful,
serious, focused, bored, confused, skeptical, irritated,
disappointed, excited, playful, uncomfortable, sleepy,
worried, tense, calm, chill, stressed, anxious-looking
Labels such as stressed, worried, and anxious-looking are visual-expression heuristics only. They are not medical, psychological, security, or truth-detection conclusions.

Requirements
Windows, macOS, or Linux

Python 3.12 recommended

Webcam

Good lighting for best detection quality

Performance Disclaimer
Note: The performance, frame rate, and processing speed of this application depend heavily on your PC's processing power (CPU, GPU, and RAM availability). Lower-end hardware may experience increased latency during face mesh tracking and emotion analysis.

Setup
Create and activate a virtual environment:

PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
Install dependencies:

PowerShell
pip install -r requirements.txt
The first install and first run can take several minutes because TensorFlow, MediaPipe, and DeepFace model files are large.

Run
From the project folder:

PowerShell
python app.py
On Windows, you can also double-click:

Plaintext
run_app.bat
Press q inside the camera window to quit.

Known Face Recognition
Known-person recognition is optional. If no reference photos are added, faces are labeled Unknown while expressions still work.

Create one folder per person inside known_faces:

Plaintext
known_faces/
  Ada/
    ada_1.jpg
    ada_2.jpg
  Ben/
    ben_1.jpg
Use clear, front-facing photos for better recognition. Keep private face photos out of GitHub; this repo ignores everything inside known_faces except the placeholder .gitkeep.

Options
Use a different camera:

PowerShell
python app.py --camera 1
Analyze less often on slower computers:

PowerShell
python app.py --refresh 2
Use a different known-faces folder:

PowerShell
python app.py --known-faces C:\path\to\known_faces
Troubleshooting
If the camera window does not appear, run run_app.bat so errors stay visible in a console window.

If no face box appears, improve lighting, face the camera directly, and move closer.

If emotion labels take time to appear, wait for DeepFace/TensorFlow to finish loading. The camera window is designed to open before the heavier AI model finishes loading.

If dependency installation becomes inconsistent, recreate the environment:

PowerShell
Remove-Item -Recurse -Force .venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Privacy
This app processes webcam frames locally. Known-face reference images are stored locally in known_faces/ and are ignored by Git by default.