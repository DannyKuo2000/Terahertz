"""Legacy teacher_student command. New experiments can use test.py directly."""
from test import main
from checkpoints import load_student_checkpoint  # Legacy import for analysis scripts.


if __name__ == "__main__":
    main(force_mode="teacher_student")
