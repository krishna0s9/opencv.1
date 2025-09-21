import cv2
import face_recognition
import pickle
import json
import os
from datetime import datetime
import numpy as np


class AttendanceSystem:
    def __init__(self, encodings_file="face_encodings.pkl", student_data_file="student_data.json",
                 attendance_file="attendance.json", class_name="CS101"):
        """
        Initialize the attendance monitoring system.

        Args:
            encodings_file (str): Path to face encodings file
            student_data_file (str): Path to student data file
            attendance_file (str): Path to attendance log file
            class_name (str): Name of the class/subject
        """
        self.encodings_file = encodings_file
        self.student_data_file = student_data_file
        self.attendance_file = attendance_file
        self.class_name = class_name

        # Load face encodings and student data
        self.known_face_encodings = []
        self.known_face_names = []
        self.student_data = {}
        self.marked_attendance = set()  # Track marked attendance for this session

        self.load_data()

    def load_data(self):
        """Load face encodings and student data from files."""
        try:
            # Load face encodings
            if os.path.exists(self.encodings_file):
                with open(self.encodings_file, 'rb') as f:
                    data = pickle.load(f)
                    self.known_face_encodings = data['encodings']
                    self.known_face_names = data['names']
                print(f"Loaded {len(self.known_face_names)} face encodings")
            else:
                print(f"Face encodings file {self.encodings_file} not found!")
                print("Please run train_encodings.py first to create face encodings.")
                return False

            # Load student data
            if os.path.exists(self.student_data_file):
                with open(self.student_data_file, 'r') as f:
                    self.student_data = json.load(f)
                print(f"Loaded data for {len(self.student_data)} students")
            else:
                print(f"Student data file {self.student_data_file} not found!")
                return False

            return True

        except Exception as e:
            print(f"Error loading data: {str(e)}")
            return False

    def load_attendance_history(self):
        """Load existing attendance records."""
        if os.path.exists(self.attendance_file):
            try:
                with open(self.attendance_file, 'r') as f:
                    attendance_data = json.load(f)
                    return attendance_data
            except Exception as e:
                print(f"Error loading attendance history: {str(e)}")
                return []
        return []

    def save_attendance(self, student_name, roll_number):
        """Save attendance record to JSON file."""
        try:
            # Load existing attendance
            attendance_records = self.load_attendance_history()

            # Create new attendance record
            attendance_record = {
                "student_name": student_name,
                "roll_number": roll_number,
                "class_name": self.class_name,
                "date": datetime.now().strftime("%Y-%m-%d"),
                "time": datetime.now().strftime("%H:%M:%S"),
                "timestamp": datetime.now().isoformat()
            }

            # Add to records
            attendance_records.append(attendance_record)

            # Save back to file
            with open(self.attendance_file, 'w') as f:
                json.dump(attendance_records, f, indent=2)

            print(f"Attendance saved for {student_name} ({roll_number})")
            return True

        except Exception as e:
            print(f"Error saving attendance: {str(e)}")
            return False

    def is_already_marked(self, student_name):
        """Check if student has already been marked present in this session."""
        today = datetime.now().strftime("%Y-%m-%d")
        session_key = f"{student_name}_{self.class_name}_{today}"
        return session_key in self.marked_attendance

    def mark_attendance(self, student_name):
        """Mark attendance for a student."""
        if student_name in self.student_data:
            roll_number = self.student_data[student_name]["roll_number"]

            # Check if already marked today
            if self.is_already_marked(student_name):
                return False, "Already marked"

            # Save attendance
            if self.save_attendance(student_name, roll_number):
                # Add to marked set
                today = datetime.now().strftime("%Y-%m-%d")
                session_key = f"{student_name}_{self.class_name}_{today}"
                self.marked_attendance.add(session_key)
                return True, "Attendance marked"
            else:
                return False, "Error saving"
        else:
            return False, "Student not found"

    def run_attendance_system(self):
        """Run the main attendance monitoring system."""
        if not self.known_face_encodings:
            print("No face encodings available. Please train the system first.")
            return

        # Initialize webcam
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: Could not open webcam")
            return

        print(f"Starting attendance system for class: {self.class_name}")
        print("Press 'q' to quit, 'r' to reset marked attendance")

        # Set webcam resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        while True:
            # Capture frame
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break

            # Resize frame for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            # Find face locations and encodings
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(
                rgb_small_frame, face_locations)

            # Process each face
            for face_encoding, face_location in zip(face_encodings, face_locations):
                # Compare with known faces
                matches = face_recognition.compare_faces(
                    self.known_face_encodings, face_encoding)
                face_distances = face_recognition.face_distance(
                    self.known_face_encodings, face_encoding)

                # Find best match
                best_match_index = np.argmin(face_distances)

                if matches[best_match_index] and face_distances[best_match_index] < 0.6:
                    # Face recognized
                    student_name = self.known_face_names[best_match_index]

                    # Scale back up face locations
                    top, right, bottom, left = face_location
                    top *= 4
                    right *= 4
                    bottom *= 4
                    left *= 4

                    # Draw rectangle around face
                    cv2.rectangle(frame, (left, top),
                                  (right, bottom), (0, 255, 0), 2)

                    # Check if already marked
                    if self.is_already_marked(student_name):
                        # Already marked - show in blue
                        cv2.rectangle(frame, (left, bottom - 35),
                                      (right, bottom), (255, 0, 0), cv2.FILLED)
                        cv2.putText(frame, f"{student_name} - Already Marked",
                                    (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
                    else:
                        # Mark attendance
                        success, message = self.mark_attendance(student_name)

                        if success:
                            # Successfully marked - show in green
                            cv2.rectangle(frame, (left, bottom - 35),
                                          (right, bottom), (0, 255, 0), cv2.FILLED)
                            cv2.putText(frame, f"{student_name} - Attendance Marked!",
                                        (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

                            # Show confirmation message
                            cv2.putText(frame, "Attendance has been marked",
                                        (10, 30), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)
                        else:
                            # Error - show in red
                            cv2.rectangle(frame, (left, bottom - 35),
                                          (right, bottom), (0, 0, 255), cv2.FILLED)
                            cv2.putText(frame, f"{student_name} - {message}",
                                        (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
                else:
                    # Unknown face
                    top, right, bottom, left = face_location
                    top *= 4
                    right *= 4
                    bottom *= 4
                    left *= 4

                    cv2.rectangle(frame, (left, top),
                                  (right, bottom), (0, 0, 255), 2)
                    cv2.rectangle(frame, (left, bottom - 35),
                                  (right, bottom), (0, 0, 255), cv2.FILLED)
                    cv2.putText(frame, "Unknown Student",
                                (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

            # Add class info to frame
            cv2.putText(frame, f"Class: {self.class_name}",
                        (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)

            # Add instructions
            cv2.putText(frame, "Press 'q' to quit, 'r' to reset",
                        (10, frame.shape[0] - 50), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

            # Display frame
            cv2.imshow('College Attendance Monitoring System', frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.marked_attendance.clear()
                print("Reset marked attendance for this session")

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("Attendance system stopped.")


def main():
    """Main function to run the attendance system."""
    print("College Attendance Monitoring System")
    print("=" * 40)

    # Get class name from user
    class_name = input("Enter class name (default: CS101): ").strip()
    if not class_name:
        class_name = "CS101"

    # Initialize and run attendance system
    attendance_system = AttendanceSystem(class_name=class_name)
    attendance_system.run_attendance_system()


if __name__ == "__main__":
    main()
