import json
from datetime import datetime


def view_attendance_records(attendance_file="attendance.json"):
    """View attendance records from JSON file."""

    if not os.path.exists(attendance_file):
        print(f"Attendance file {attendance_file} not found!")
        return

    try:
        with open(attendance_file, 'r') as f:
            records = json.load(f)

        if not records:
            print("No attendance records found.")
            return

        print(f"\nAttendance Records ({len(records)} total)")
        print("=" * 60)

        # Group by date
        by_date = {}
        for record in records:
            date = record['date']
            if date not in by_date:
                by_date[date] = []
            by_date[date].append(record)

        # Display by date
        for date in sorted(by_date.keys(), reverse=True):
            print(f"\nDate: {date}")
            print("-" * 40)

            for record in sorted(by_date[date], key=lambda x: x['time']):
                print(
                    f"  {record['time']} - {record['student_name']} ({record['roll_number']}) - {record['class_name']}")

        # Summary statistics
        print(f"\nSummary:")
        print(f"  Total records: {len(records)}")
        print(
            f"  Unique students: {len(set(r['student_name'] for r in records))}")
        print(f"  Classes: {', '.join(set(r['class_name'] for r in records))}")

    except Exception as e:
        print(f"Error reading attendance file: {str(e)}")


def export_attendance_csv(attendance_file="attendance.json", output_file="attendance.csv"):
    """Export attendance records to CSV format."""

    if not os.path.exists(attendance_file):
        print(f"Attendance file {attendance_file} not found!")
        return

    try:
        with open(attendance_file, 'r') as f:
            records = json.load(f)

        if not records:
            print("No attendance records to export.")
            return

        # Write CSV
        with open(output_file, 'w') as f:
            f.write("Student Name,Roll Number,Class,Date,Time\n")
            for record in records:
                f.write(
                    f"{record['student_name']},{record['roll_number']},{record['class_name']},{record['date']},{record['time']}\n")

        print(f"Attendance records exported to {output_file}")

    except Exception as e:
        print(f"Error exporting to CSV: {str(e)}")


if __name__ == "__main__":
    import os

    print("Attendance Management Tools")
    print("=" * 30)

    while True:
        print("\nOptions:")
        print("1. View attendance records")
        print("2. Export to CSV")
        print("3. Exit")

        choice = input("\nEnter your choice (1-3): ").strip()

        if choice == '1':
            view_attendance_records()
        elif choice == '2':
            export_attendance_csv()
        elif choice == '3':
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")
