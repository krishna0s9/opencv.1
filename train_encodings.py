import os
import pickle
import face_recognition
from PIL import Image
import json


def train_face_encodings(students_folder="students", encodings_file="face_encodings.pkl"):
    """
    Train face encodings from student images.

    Args:
        students_folder (str): Path to folder containing student subfolders
        encodings_file (str): Output file to save encodings
    """

    known_face_encodings = []
    known_face_names = []
    student_data = {}

    print("Starting face encoding training...")

    # Check if students folder exists
    if not os.path.exists(students_folder):
        print(f"Creating {students_folder} folder...")
        os.makedirs(students_folder)
        print(f"Please add student folders with images to {students_folder}")
        print("Each student should have their own folder named with their roll number")
        print("Example: students/2023001/photo1.jpg, students/2023001/photo2.jpg")
        return

    # Process each student folder
    for student_folder in os.listdir(students_folder):
        student_path = os.path.join(students_folder, student_folder)

        if not os.path.isdir(student_path):
            continue

        print(f"Processing student: {student_folder}")

        # Get student name from folder name or first image
        student_name = student_folder
        roll_number = student_folder

        # Process all images in the student folder
        image_files = [f for f in os.listdir(student_path)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]

        if not image_files:
            print(f"  No images found for student {student_folder}")
            continue

        student_encodings = []

        for image_file in image_files:
            image_path = os.path.join(student_path, image_file)

            try:
                # Load image
                image = face_recognition.load_image_file(image_path)

                # Find face encodings
                face_encodings = face_recognition.face_encodings(image)

                if len(face_encodings) > 0:
                    # Use the first face found
                    face_encoding = face_encodings[0]
                    student_encodings.append(face_encoding)
                    print(f"  Found face in {image_file}")
                else:
                    print(f"  No face found in {image_file}")

            except Exception as e:
                print(f"  Error processing {image_file}: {str(e)}")

        if student_encodings:
            # Average the encodings for better accuracy
            avg_encoding = sum(student_encodings) / len(student_encodings)
            known_face_encodings.append(avg_encoding)
            known_face_names.append(student_name)

            # Store student data
            student_data[student_name] = {
                "roll_number": roll_number,
                "name": student_name,
                "encoding_count": len(student_encodings)
            }

            print(
                f"  Added {student_name} with {len(student_encodings)} face encodings")
        else:
            print(f"  No valid faces found for student {student_folder}")

    # Save encodings and student data
    if known_face_encodings:
        # Save face encodings
        with open(encodings_file, 'wb') as f:
            pickle.dump({
                'encodings': known_face_encodings,
                'names': known_face_names
            }, f)

        # Save student data
        with open('student_data.json', 'w') as f:
            json.dump(student_data, f, indent=2)

        print(f"\nTraining completed!")
        print(f"Found {len(known_face_names)} students:")
        for name in known_face_names:
            print(f"  - {name}")
        print(f"\nEncodings saved to: {encodings_file}")
        print(f"Student data saved to: student_data.json")
    else:
        print("No face encodings found. Please check your student images.")


if __name__ == "__main__":
    train_face_encodings()
